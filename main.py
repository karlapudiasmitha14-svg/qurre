from typing import Literal, Optional

import json
import time

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import db
from chat import (AIError, AINotConfigured, ask_ai, is_red_flag, retrieve,
                  RED_FLAG_TEXT)
from predict import predict_risk, artifact

NAN = float("nan")

app = FastAPI(title="Qurre API")
db.init()  # creates qurre.db and its tables the first time

# lets the web page (running on port 5173) call this API
app.add_middleware(
    CORSMiddleware,
    # this computer, plus other devices on the same home/college Wi-Fi (for trying it on a phone)
    allow_origin_regex=(
        r"http://(localhost|127\.0\.0\.1|192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}):5173"
    ),
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_con():
    con = db.connect()
    try:
        yield con
    finally:
        con.close()


def optional_user(authorization: Optional[str] = Header(default=None), con=Depends(get_con)):
    return db.user_from_header(con, authorization)


def require_user(user=Depends(optional_user)):
    if user is None:
        raise HTTPException(status_code=401, detail="Please log in")
    return user


class Answers(BaseModel):
    # every answer is optional: anything left out is filled in by the model's imputer
    age: Optional[int] = Field(default=None, ge=12, le=60)
    height_cm: Optional[float] = Field(default=None, ge=120, le=220)
    weight_kg: Optional[float] = Field(default=None, ge=30, le=200)
    waist_inch: Optional[float] = Field(default=None, ge=18, le=60)
    hip_inch: Optional[float] = Field(default=None, ge=24, le=70)
    cycle_regular: Optional[bool] = None
    period_days: Optional[int] = Field(default=None, ge=1, le=15)
    weight_gain: Optional[bool] = None
    hair_growth: Optional[bool] = None
    skin_darkening: Optional[bool] = None
    hair_loss: Optional[bool] = None
    pimples: Optional[bool] = None
    fast_food: Optional[bool] = None
    regular_exercise: Optional[bool] = None


def num(x):
    return NAN if x is None else x


def flag(x):
    return NAN if x is None else int(x)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(a: Answers, user=Depends(optional_user), con=Depends(get_con)):
    bmi = a.weight_kg / (a.height_cm / 100) ** 2 if a.weight_kg and a.height_cm else NAN
    whr = a.waist_inch / a.hip_inch if a.waist_inch and a.hip_inch else NAN
    answers = {
        "Age (yrs)": num(a.age),
        "BMI": bmi,
        "Cycle(R/I)": NAN if a.cycle_regular is None else (2 if a.cycle_regular else 4),
        "Cycle length(days)": num(a.period_days),
        "Weight gain(Y/N)": flag(a.weight_gain),
        "hair growth(Y/N)": flag(a.hair_growth),
        "Skin darkening (Y/N)": flag(a.skin_darkening),
        "Hair loss(Y/N)": flag(a.hair_loss),
        "Pimples(Y/N)": flag(a.pimples),
        "Fast food (Y/N)": flag(a.fast_food),
        "Reg.Exercise(Y/N)": flag(a.regular_exercise),
        "WHR": whr,
    }
    result = predict_risk(answers)
    # age is a dataset pattern, not something to show users as a "factor";
    # tiny effects (usually unanswered questions) are hidden too
    result["factors"] = [
        f for f in result["factors"] if f["factor"] != "Age" and abs(f["strength"]) >= 0.1
    ]
    result["answers_used"] = sum(1 for v in answers.values() if v == v)  # NaN != NaN
    result["model_version"] = artifact["version"]
    result["disclaimer"] = "This is a screening result, not a diagnosis."
    if user is not None:  # logged in: keep the result so it is still there next time
        db.save_assessment(con, user["id"], a.model_dump(), result)
        result["saved"] = True
    return result


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=600)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=500)
    risk_band: Optional[str] = None
    history: list[Turn] = Field(default_factory=list, max_length=6)


@app.post("/chat")
def chat(c: ChatIn):
    # safety check first: the AI is never asked about possible emergencies
    if is_red_flag(c.message):
        return {"red_flag": True, "text": RED_FLAG_TEXT, "source": "Qurre safety check"}
    notes = retrieve(c.message)
    try:
        text = ask_ai(c.message, notes, c.risk_band, [t.model_dump() for t in c.history])
    except AINotConfigured:
        raise HTTPException(status_code=503, detail="AI is not set up yet")
    except AIError:
        raise HTTPException(status_code=502, detail="AI is unavailable right now")
    source = ", ".join(n["title"] for n in notes) if notes else "General guidance"
    return {"red_flag": False, "text": text, "source": source}


# ---------------- accounts ----------------
class Creds(BaseModel):
    email: str = Field(max_length=200)
    password: str = Field(min_length=8, max_length=200)


_failed = {}  # email -> times of recent wrong passwords (slows down password guessing)


def _too_many(email):
    now = time.time()
    _failed[email] = [t for t in _failed.get(email, []) if now - t < 300]
    return len(_failed[email]) >= 5


@app.post("/auth/signup", status_code=201)
def signup(c: Creds, con=Depends(get_con)):
    email = db.clean_email(c.email)
    if email is None:
        raise HTTPException(status_code=422, detail="Please enter a valid email")
    if con.execute("SELECT 1 FROM users WHERE email = ?", (email,)).fetchone():
        raise HTTPException(status_code=409, detail="An account with this email already exists")
    cur = con.execute("INSERT INTO users (email, password_hash) VALUES (?, ?)",
                      (email, db.hash_password(c.password)))
    con.commit()
    token = db.new_session(con, cur.lastrowid)
    return {"token": token, "user": {"email": email, "info": {}}}


@app.post("/auth/login")
def login(c: Creds, con=Depends(get_con)):
    email = (db.clean_email(c.email) or c.email.strip().lower())[:200]
    if _too_many(email):
        raise HTTPException(status_code=429, detail="Too many tries. Please wait a few minutes.")
    row = con.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
    if row is None or not db.check_password(c.password, row["password_hash"]):
        _failed.setdefault(email, []).append(time.time())
        raise HTTPException(status_code=401, detail="Wrong email or password")
    _failed.pop(email, None)
    return {"token": db.new_session(con, row["id"]), "user": db.user_json(row)}


@app.post("/auth/logout")
def logout(authorization: Optional[str] = Header(default=None), con=Depends(get_con)):
    db.end_session(con, authorization)
    return {"ok": True}


@app.get("/me")
def me(user=Depends(require_user), con=Depends(get_con)):
    return {**db.user_json(user), "assessment": db.latest_assessment(con, user["id"]),
            "logs": db.list_logs(con, user["id"])}


class InfoIn(BaseModel):
    info: dict[str, str]


@app.put("/me/info")
def put_info(body: InfoIn, user=Depends(require_user), con=Depends(get_con)):
    db.save_info(con, user["id"], body.info)
    return {"ok": True}


class LogIn(BaseModel):
    data: dict


@app.put("/logs/{log_date}")
def put_log(log_date: str, body: LogIn, user=Depends(require_user), con=Depends(get_con)):
    if not (2 <= len(log_date) <= 20) or len(json.dumps(body.data)) > 5000:
        raise HTTPException(status_code=422, detail="Invalid log")
    db.save_log(con, user["id"], log_date, body.data)
    return {"ok": True}


@app.get("/logs")
def get_logs(user=Depends(require_user), con=Depends(get_con)):
    return db.list_logs(con, user["id"])


@app.get("/export")
def export(user=Depends(require_user), con=Depends(get_con)):
    rows = con.execute("SELECT created_at, answers_json, result_json FROM assessments WHERE user_id = ? "
                       "ORDER BY id", (user["id"],)).fetchall()
    return {
        **db.user_json(user),
        "assessments": [{"created_at": r["created_at"], "answers": json.loads(r["answers_json"]),
                         "result": json.loads(r["result_json"])} for r in rows],
        "logs": db.list_logs(con, user["id"]),
    }


@app.delete("/account")
def delete_account(user=Depends(require_user), con=Depends(get_con)):
    db.delete_user(con, user["id"])  # removes the account and every saved record
    return {"ok": True}
