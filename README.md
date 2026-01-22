---
title: Forecasting Sales GRU API
emoji: 📈
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
---

# Forecasting Sales API
API untuk prediksi penjualan harian menggunakan model GRU (Keras .h5).

- POST /forecast/run → tanpa events
- POST /forecast/run-with-events → dengan events (kirim JSON string via query)

Upload file CSV sales historis di Swagger (/docs).