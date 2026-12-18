# AI Chess Arena — Gemini Alpha vs Gemini Beta

Aplicação FastAPI para uma melhor de três entre duas personas independentes do Gemini.

## Variáveis no Render
- `GEMINI_API_KEY`: chave privada do Google AI Studio.
- `GEMINI_MODEL`: modelo principal (padrão `gemini-3.8-flash`).
- `GEMINI_FALLBACK_MODEL`: modelo alternativo (padrão `gemini-3.5-flash-lite`).
- `ADMIN_PASSWORD`: senha forte para iniciar o campeonato.
- `MOVE_DELAY_SECONDS`: intervalo entre lances (padrão 1.5).

## Resiliência da API
- Erros temporários HTTP 408, 429, 500, 502, 503, 504 e 529 recebem até cinco tentativas por modelo.
- As tentativas usam espera exponencial com pequena variação aleatória (jitter).
- Se o modelo principal continuar indisponível, o servidor tenta o modelo alternativo.
- A posição só é atualizada depois que um lance legal é recebido; uma falha de API não aplica um lance fictício.
- Erros permanentes, como chave inválida ou falta de permissão, não entram em repetição automática.

## Render
Build command: `pip install -r requirements.txt`
Start command: `uvicorn app:app --host 0.0.0.0 --port $PORT`

O endpoint `/api/health` informa se a chave e a senha foram configuradas, sem revelar seus valores.
