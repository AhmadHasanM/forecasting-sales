FROM python:3.11-slim

# Buat non-root user (wajib Hugging Face)
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH

# Working dir
WORKDIR $HOME/app

# Copy requirements dulu (untuk cache layer pip)
COPY --chown=user:user requirements.txt $HOME/app/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy seluruh app (termasuk model .h5)
COPY --chown=user:user . $HOME/app

# Expose port default HF Spaces
EXPOSE 7860

# Jalankan FastAPI
CMD ["uvicorn", "app.main:router", "--host", "0.0.0.0", "--port", "7860"]