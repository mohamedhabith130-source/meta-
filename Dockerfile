# ── Base image ────────────────────────────────
FROM python:3.11-slim

# ── Set working directory ─────────────────────
WORKDIR /app

# ── Copy project files ────────────────────────
COPY . .

# ── Install dependencies ──────────────────────
RUN pip install --no-cache-dir -r requirements.txt

# ── Create __init__.py files so Python finds packages ──
RUN touch env/__init__.py tasks/__init__.py graders/__init__.py

# ── Expose port for HuggingFace Spaces ───────
EXPOSE 7860

# ── Start the API server ──────────────────────
CMD ["python", "app.py"]
