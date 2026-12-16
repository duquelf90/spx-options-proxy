"""
SPX Options Proxy — alimenta el GEX engine de misterevenue.com con datos reales de opciones SPX.

Corre en Render.com como servicio web independiente.
Endpoints:
  GET /spx/options  → options chain completa (0-14 DTE, hasta 10 expiraciones)
  GET /spx/spot     → solo el spot price de SPX (rápido, sin options)
  GET /health       → health check
"""
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Optional

import pandas as pd
import yfinance as yf
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("spx-proxy")

CACHE: dict = {}
CACHE_TTL_S = int(os.getenv("CACHE_TTL_S", "15"))


# ── Sesión curl_cffi con impersonate="chrome" para evitar bloqueo de Yahoo ──
def _make_session():
    """
    Crea una sesión curl_cffi que imita el fingerprint TLS de Chrome.
    Yahoo bloquea IPs de datacenter (Render, AWS) si detecta TLS de un bot.
    """
    try:
        from curl_cffi.requests import Session as CurlSession
        s = CurlSession(impersonate="chrome")
        s.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
        })
        log.info("Usando curl_cffi con Chrome TLS fingerprint")
        return s
    except Exception as e:
        log.warning(f"No se pudo crear curl_cffi session: {e}. Usando requests simple.")
        import requests
        s = requests.Session()
        s.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
        })
        return s


_SESSION = _make_session()


def _get_spx() -> yf.Ticker:
    return yf.Ticker("^SPX", session=_SESSION)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-carga el SPX ticker al arrancar para evitar cold start lento."""
    try:
        spx = _get_spx()
        _ = spx.info
        log.info("SPX ticker pre-cargado exitosamente")
    except Exception as e:
        log.warning(f"No se pudo pre-cargar SPX: {e}")
    yield


# ── Modelos Pydantic para Swagger ──


class HealthResponse(BaseModel):
    status: str = Field(..., description="Estado del servicio")
    service: str = Field(..., description="Nombre del servicio")


class SpotResponse(BaseModel):
    spot: float = Field(..., description="Precio actual del índice SPX (regularMarketPrice)")


class Contract(BaseModel):
    strike: float = Field(..., description="Precio de ejercicio")
    type: str = Field(..., description="Tipo: 'call' o 'put'")
    expiry: str = Field(..., description="Fecha de expiración (YYYY-MM-DD)")
    bid: Optional[float] = Field(None, description="Precio bid")
    ask: Optional[float] = Field(None, description="Precio ask")
    iv: Optional[float] = Field(None, description="Volatilidad implícita")
    openInterest: Optional[int] = Field(None, description="Open Interest")


class OptionsResponse(BaseModel):
    spot: float = Field(..., description="Precio actual del índice SPX")
    availableExpirations: list[str] = Field(..., description="Lista de fechas de expiración incluidas")
    contracts: list[Contract] = Field(..., description="Lista de contratos de opciones")


# ── App ──

app = FastAPI(
    title="SPX Options Proxy",
    description=(
        "Proxy que expone datos de opciones del índice **S&P 500 (^SPX)** "
        "obtenidos desde Yahoo Finance. Diseñado para alimentar motores de "
        "GEX (Gamma Exposure) y análisis de opciones.\n\n"
        "## Uso\n"
        "- Sin filtros: devuelve todas las expiraciones disponibles en los próximos 14 días (máx. 10).\n"
        "- Con `?expiry=YYYY-MM-DD`: solo los contratos de esa fecha.\n"
        "- Con `?option_type=call` o `?option_type=put`: filtra por tipo."
    ),
    version="2.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


# ── Helpers ──


def _cache_or_fetch(key: str, ttl: int, fetcher):
    now = datetime.now().timestamp()
    if key in CACHE and (now - CACHE[key]["ts"]) < ttl:
        return CACHE[key]["data"]
    data = fetcher()
    CACHE[key] = {"data": data, "ts": now}
    return data


def _safe_float(v, default=None):
    if v is None:
        return default
    try:
        f = float(v)
        if pd.isna(f):
            return default
        return f
    except (ValueError, TypeError):
        return default


def _safe_int(v, default=None):
    if v is None:
        return default
    try:
        i = int(v)
        if pd.isna(i):
            return default
        return i
    except (ValueError, TypeError):
        return default


# ── Endpoints ──


@app.get("/health", response_model=HealthResponse, tags=["Monitor"])
def health():
    """Health check del servicio."""
    return {"status": "ok", "service": "spx-options-proxy"}


@app.get("/debug", tags=["Monitor"])
def debug():
    """Diagnóstico para ver si curl_cffi funciona con Yahoo."""
    import sys
    info = {
        "python": sys.version,
        "session_type": type(_SESSION).__module__ + "." + type(_SESSION).__qualname__,
        "curl_cffi_available": True,
    }
    try:
        from curl_cffi.requests import Session as CurlSession
        info["curl_cffi_ok"] = isinstance(_SESSION, CurlSession)
    except Exception:
        info["curl_cffi_available"] = False
        info["curl_cffi_ok"] = False

    # Test Yahoo connection
    try:
        spx = _get_spx()
        t0 = datetime.now()
        info_spx = spx.info
        elapsed = (datetime.now() - t0).total_seconds()
        info["yahoo_status"] = "ok"
        info["yahoo_elapsed_s"] = round(elapsed, 2)
        info["spot"] = info_spx.get("regularMarketPrice", "N/A")
    except Exception as e:
        info["yahoo_status"] = "error"
        info["yahoo_error"] = str(e)

    return info


@app.get("/spx/spot", response_model=SpotResponse, tags=["SPX"])
def get_spot():
    """
    Obtiene el precio spot actual del índice S&P 500.

    Fuente: Yahoo Finance `^SPX.info.regularMarketPrice`.
    Resultado en caché por 15 segundos.
    """
    def fetch():
        spx = _get_spx()
        info = spx.info or {}
        return {"spot": info.get("regularMarketPrice") or info.get("previousClose") or 0}

    try:
        result = _cache_or_fetch("spot", 15, fetch)
        return JSONResponse(result)
    except Exception as e:
        log.error(f"Error fetching spot: {e}")
        raise HTTPException(500, f"Failed to fetch spot: {e}")


@app.get("/spx/options", response_model=OptionsResponse, tags=["SPX"])
def get_options(
    expiry: Optional[str] = Query(
        None,
        description="Fecha de expiración específica en formato YYYY-MM-DD. Si se omite, devuelve las expiraciones disponibles en los próximos 14 días (máx. 10).",
        examples=["2026-12-18"],
    ),
    option_type: Optional[str] = Query(
        None,
        description="Filtrar por tipo de opción: `call` o `put`. Si se omite, devuelve ambos.",
        examples=["put"],
    ),
):
    """
    Obtiene la cadena de opciones (options chain) del índice S&P 500.

    ### Comportamiento
    - **Sin filtros**: devuelve todas las expiraciones dentro de los próximos 14 días (máximo 10).
    - **`?expiry=YYYY-MM-DD`**: devuelve solo los contratos de esa fecha específica.
    - **`?option_type=call`** o **`?option_type=put`**: filtra solo calls o solo puts.
    - Los parámetros se pueden combinar.

    ### Cache
    Resultado en caché por `CACHE_TTL_S` segundos (default: 15).
    La clave de caché incluye los parámetros para no mezclar respuestas.
    """
    def fetch():
        spx = _get_spx()
        raw_expirations = spx.options

        if not raw_expirations:
            raise ValueError("No expiration dates returned from Yahoo")

        if expiry:
            if expiry not in raw_expirations:
                raise ValueError(f"Expiration {expiry} not available from Yahoo")
            targets = [expiry]
        else:
            cutoff = (datetime.now() + timedelta(days=14)).strftime("%Y-%m-%d")
            targets = sorted([d for d in raw_expirations if d <= cutoff])[:10]

        if not targets:
            raise ValueError("No expirations available")

        info = spx.info or {}
        spot = _safe_float(info.get("regularMarketPrice")) or _safe_float(info.get("previousClose")) or 0
        all_contracts = []

        with ThreadPoolExecutor(max_workers=4) as executor:
            future_map = {
                executor.submit(spx.option_chain, exp): exp for exp in targets
            }

            for future in as_completed(future_map):
                exp = future_map[future]
                try:
                    chain = future.result()
                except Exception as e:
                    log.warning(f"Error fetching {exp}: {e}")
                    continue

                for _, row in chain.calls.iterrows():
                    if option_type == "put":
                        continue
                    strike = _safe_float(row.get("strike"))
                    if not strike or strike <= 0:
                        continue
                    all_contracts.append({
                        "strike": strike,
                        "type": "call",
                        "expiry": exp,
                        "bid": _safe_float(row.get("bid")),
                        "ask": _safe_float(row.get("ask")),
                        "iv": _safe_float(row.get("impliedVolatility")),
                        "openInterest": _safe_int(row.get("openInterest")),
                    })

                for _, row in chain.puts.iterrows():
                    if option_type == "call":
                        continue
                    strike = _safe_float(row.get("strike"))
                    if not strike or strike <= 0:
                        continue
                    all_contracts.append({
                        "strike": strike,
                        "type": "put",
                        "expiry": exp,
                        "bid": _safe_float(row.get("bid")),
                        "ask": _safe_float(row.get("ask")),
                        "iv": _safe_float(row.get("impliedVolatility")),
                        "openInterest": _safe_int(row.get("openInterest")),
                    })

        return {
            "spot": spot or 0,
            "availableExpirations": targets,
            "contracts": all_contracts,
        }

    cache_key = f"options_{expiry or 'all'}_{option_type or 'all'}"
    try:
        result = _cache_or_fetch(cache_key, CACHE_TTL_S, fetch)
        return JSONResponse(result)
    except Exception as e:
        raise HTTPException(500, f"Failed to fetch options: {e}")


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", "80"))
    uvicorn.run(app, host="0.0.0.0", port=port)