import os
import re
import json
import hmac
import asyncio
import random
from datetime import datetime, timezone

import chess
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from google import genai
from google.genai import types

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite").strip()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")
MOVE_DELAY_SECONDS = max(0.0, float(os.getenv("MOVE_DELAY_SECONDS", "1.5")))
MAX_PLIES = 300

app = FastAPI(title="AI Chess Arena — Gemini vs Gemini")
app.mount("/static", StaticFiles(directory="static"), name="static")
# Desativa retries internos para que o backoff controlado abaixo seja previsível.
# O SDK recebe apenas uma tentativa; ask_gemini controla as novas tentativas.
gemini_client = (
    genai.Client(
        api_key=GEMINI_API_KEY,
        http_options=types.HttpOptions(
            retry_options=types.HttpRetryOptions(attempts=1)
        ),
    )
    if GEMINI_API_KEY else None
)

PIECES = {
    "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
    "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟",
}
PLAYERS = ("Gemini Alpha", "Gemini Beta")

def now():
    return datetime.now(timezone.utc).isoformat()

def board_payload(board):
    return [
        [PIECES[board.piece_at(chess.square(file, rank)).symbol()]
         if board.piece_at(chess.square(file, rank)) else ""
         for file in range(8)]
        for rank in range(7, -1, -1)
    ]

def fresh_state():
    return {
        "status": "idle",
        "message": "Arena pronta. O organizador pode iniciar a melhor de três.",
        "round": 0,
        "white": None,
        "black": None,
        "fen": chess.Board().fen(),
        "board": board_payload(chess.Board()),
        "moves": [],
        "games": [],
        "scores": {PLAYERS[0]: 0, PLAYERS[1]: 0},
        "turn": None,
        "result": None,
        "updated_at": now(),
    }

state = fresh_state()
tournament_task = None
state_lock = asyncio.Lock()

def public_state():
    return json.loads(json.dumps(state))

async def publish():
    state["updated_at"] = now()

def parse_move(answer, board):
    legal = {move.uci(): move for move in board.legal_moves}
    text = (answer or "").lower().replace("`", " ")
    candidates = re.findall(r"(?<![a-h1-8])[a-h][1-8][a-h][1-8][qrbn]?(?![a-h1-8])", text)
    for candidate in candidates:
        if candidate in legal:
            return legal[candidate]
    return None

def make_prompt(board, player, style, previous_error=""):
    legal = " ".join(sorted(move.uci() for move in board.legal_moves))
    side = "White" if board.turn == chess.WHITE else "Black"
    correction = f"\nYour previous response was invalid ({previous_error}). Choose again." if previous_error else ""
    return (
        f"You are {player}, an independent chess engine contestant playing {side}. "
        f"Your style: {style}. Play strong legal chess.\n"
        f"Position (FEN): {board.fen()}\n"
        f"Legal moves in UCI: {legal}\n"
        "Return exactly one move from that legal list in UCI notation, with no explanation. "
        "Example: e2e4. Do not return SAN notation."
        f"{correction}"
    )

def error_status_code(exc):
    """Extrai o status HTTP das exceções do SDK sem depender de uma classe específica."""
    for attr in ("status_code", "code", "status"):
        value = getattr(exc, attr, None)
        try:
            if value is not None:
                return int(value)
        except (TypeError, ValueError):
            pass
    match = re.search(r"\b(408|429|500|502|503|504|529)\b", str(exc))
    return int(match.group(1)) if match else None


def is_transient_error(exc):
    code = error_status_code(exc)
    if code is not None:
        return code in {408, 429, 500, 502, 503, 504, 529}
    module = exc.__class__.__module__.lower()
    name = exc.__class__.__name__.lower()
    network_exception = any(token in module for token in ("httpx", "aiohttp", "urllib3")) and any(
        token in name for token in ("timeout", "connect", "network", "protocol", "serverdisconnected")
    )
    return (
        isinstance(exc, (TimeoutError, ConnectionError))
        or network_exception
        or "timeout" in str(exc).lower()
    )


async def generate_with_retries(board, player, model, style, previous_error=""):
    """Tenta novamente falhas temporárias com espera exponencial e jitter."""
    last_error = None
    max_attempts = 5
    for attempt in range(1, max_attempts + 1):
        try:
            prompt = make_prompt(board, player, style, previous_error)
            return await asyncio.to_thread(
                gemini_client.models.generate_content,
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.2,
                    max_output_tokens=40,
                ),
            )
        except Exception as exc:
            last_error = exc
            if not is_transient_error(exc) or attempt == max_attempts:
                raise
            delay = min(2 ** (attempt - 1), 16) + random.uniform(0, 0.75)
            state["message"] = (
                f"{player}: serviço Gemini temporariamente indisponível "
                f"(HTTP {error_status_code(exc) or 'rede'}). "
                f"Nova tentativa {attempt + 1}/{max_attempts} em {delay:.1f}s..."
            )
            await publish()
            await asyncio.sleep(delay)
    raise last_error


async def ask_gemini(board, player):
    if not gemini_client:
        raise RuntimeError("GEMINI_API_KEY não está configurada no Render.")
    style = (
        "Prefer active piece development, initiative, king safety, and tactical opportunities."
        if player == PLAYERS[0] else
        "Prefer sound pawn structure, positional pressure, prophylaxis, and endgame advantages."
    )
    models_to_try = [GEMINI_MODEL]
    if GEMINI_FALLBACK_MODEL and GEMINI_FALLBACK_MODEL != GEMINI_MODEL:
        models_to_try.append(GEMINI_FALLBACK_MODEL)

    last_error = None
    for model_index, model in enumerate(models_to_try):
        previous_error = ""
        for invalid_attempt in range(3):
            try:
                response = await generate_with_retries(board, player, model, style, previous_error)
                move = parse_move(getattr(response, "text", ""), board)
                if move:
                    return move
                previous_error = (getattr(response, "text", "") or "empty response")[:120]
                state["message"] = (
                    f"{player} retornou um lance inválido. "
                    f"Solicitando correção ({invalid_attempt + 2}/3)..."
                )
                await publish()
            except Exception as exc:
                last_error = exc
                # Erros de autenticação/configuração não melhoram trocando de modelo.
                if not is_transient_error(exc):
                    raise RuntimeError(
                        f"Falha não temporária ao chamar {model}: {str(exc)[:220]}"
                    ) from exc
                break
        if model_index + 1 < len(models_to_try):
            state["message"] = (
                f"{model} continua indisponível. Tentando modelo alternativo "
                f"{GEMINI_FALLBACK_MODEL} sem alterar a posição do tabuleiro..."
            )
            await publish()

    if last_error:
        raise RuntimeError(
            "Gemini principal e modelo alternativo não responderam após novas tentativas. "
            f"O lance atual não foi aplicado. Último erro: {str(last_error)[:180]}"
        ) from last_error
    raise RuntimeError(f"{player} não retornou um lance UCI legal após as tentativas.")

async def update_position(board, round_no, white, black, moves, message):
    state.update({
        "round": round_no, "white": white, "black": black,
        "fen": board.fen(), "board": board_payload(board),
        "moves": list(moves), "turn": white if board.turn else black,
        "message": message, "status": "playing",
    })
    await publish()

def score_result(board, white, black, round_no, moves):
    outcome = board.outcome(claim_draw=True)
    result = board.result(claim_draw=True)
    if result == "1-0":
        winner, label = white, f"{white} venceu"
        state["scores"][winner] += 1
    elif result == "0-1":
        winner, label = black, f"{black} venceu"
        state["scores"][winner] += 1
    else:
        winner, label = None, "Empate"
        state["scores"][PLAYERS[0]] += 0.5
        state["scores"][PLAYERS[1]] += 0.5
    reason = outcome.termination.name.replace("_", " ").title() if outcome else "Limite de lances"
    state["games"].append({
        "number": round_no, "white": white, "black": black, "result": result,
        "winner": winner, "label": label, "reason": reason,
        "plies": board.ply(), "moves": list(moves),
    })
    state["result"] = label
    return label

async def play_game(round_no, white, black):
    board = chess.Board()
    moves = []
    await update_position(board, round_no, white, black, moves, f"Partida {round_no}: começando.")
    while not board.is_game_over(claim_draw=True) and board.ply() < MAX_PLIES:
        player = white if board.turn == chess.WHITE else black
        state["turn"] = player
        state["message"] = f"Partida {round_no}: {player} está pensando..."
        await publish()
        move = await ask_gemini(board, player)
        san = board.san(move)
        mover_color = "white" if board.turn == chess.WHITE else "black"
        board.push(move)
        moves.append({
            "number": len(moves) + 1, "player": player,
            "color": mover_color, "san": san, "uci": move.uci(),
        })
        state.update({
            "fen": board.fen(), "board": board_payload(board),
            "moves": list(moves),
            "turn": (white if board.turn == chess.WHITE else black),
            "message": f"{player} jogou {san}.",
        })
        await publish()
        if MOVE_DELAY_SECONDS:
            await asyncio.sleep(MOVE_DELAY_SECONDS)
    if board.is_game_over(claim_draw=True):
        label = score_result(board, white, black, round_no, moves)
    else:
        label = "Empate por limite de lances"
        state["scores"][PLAYERS[0]] += 0.5
        state["scores"][PLAYERS[1]] += 0.5
        state["games"].append({
            "number": round_no, "white": white, "black": black,
            "result": "1/2-1/2", "winner": None, "label": label,
            "reason": f"Limite de segurança de {MAX_PLIES} meios-lances",
            "plies": board.ply(), "moves": list(moves),
        })
    state.update({
        "fen": board.fen(), "board": board_payload(board),
        "message": f"Partida {round_no} concluída: {label}.",
        "turn": None, "result": label,
    })
    await publish()

async def run_tournament():
    try:
        state.update(fresh_state())
        state["status"] = "playing"
        state["message"] = "Campeonato iniciado: Gemini Alpha contra Gemini Beta."
        await publish()
        schedule = [
            (1, PLAYERS[0], PLAYERS[1]),
            (2, PLAYERS[1], PLAYERS[0]),
        ]
        for number, white, black in schedule:
            await play_game(number, white, black)
            if state["scores"][PLAYERS[0]] >= 2 or state["scores"][PLAYERS[1]] >= 2:
                break
        if state["scores"][PLAYERS[0]] < 2 and state["scores"][PLAYERS[1]] < 2:
            white = random.choice(PLAYERS)
            black = PLAYERS[1] if white == PLAYERS[0] else PLAYERS[0]
            state["message"] = f"Partida decisiva: {white} joga de brancas."
            await publish()
            await play_game(3, white, black)
        a, b = state["scores"][PLAYERS[0]], state["scores"][PLAYERS[1]]
        champion = PLAYERS[0] if a > b else PLAYERS[1] if b > a else "Empate no campeonato"
        state.update({
            "status": "finished", "turn": None, "result": champion,
            "message": f"Campeonato encerrado. Resultado: {champion}.",
        })
        await publish()
    except Exception as exc:
        state.update({
            "status": "error", "turn": None,
            "message": f"Campeonato interrompido: {str(exc)[:260]}",
        })
        await publish()

@app.get("/")
async def home():
    return FileResponse("static/index.html")

@app.get("/api/state")
async def get_state():
    return public_state()

@app.get("/api/health")
async def health():
    return {
        "ok": True,
        "gemini_configured": bool(GEMINI_API_KEY),
        "admin_configured": bool(ADMIN_PASSWORD),
        "model": GEMINI_MODEL,
        "fallback_model": GEMINI_FALLBACK_MODEL or None,
    }

@app.post("/api/start")
async def start_tournament(x_admin_password: str | None = Header(default=None)):
    global tournament_task
    if not ADMIN_PASSWORD:
        raise HTTPException(status_code=503, detail="Configure ADMIN_PASSWORD no Render.")
    if not x_admin_password or not hmac.compare_digest(x_admin_password, ADMIN_PASSWORD):
        raise HTTPException(status_code=401, detail="Senha de organizador incorreta.")
    if not GEMINI_API_KEY or not gemini_client:
        raise HTTPException(status_code=503, detail="Configure GEMINI_API_KEY no Render.")
    async with state_lock:
        if tournament_task and not tournament_task.done():
            raise HTTPException(status_code=409, detail="Já existe um campeonato em andamento.")
        tournament_task = asyncio.create_task(run_tournament())
    return {"ok": True, "message": "Campeonato iniciado."}

@app.post("/api/reset")
async def reset_tournament(x_admin_password: str | None = Header(default=None)):
    if not ADMIN_PASSWORD or not x_admin_password or not hmac.compare_digest(x_admin_password, ADMIN_PASSWORD):
        raise HTTPException(status_code=401, detail="Senha de organizador incorreta.")
    if tournament_task and not tournament_task.done():
        raise HTTPException(status_code=409, detail="Não é possível reiniciar durante uma partida.")
    state.update(fresh_state())
    await publish()
    return {"ok": True}
