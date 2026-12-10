FROM python:3.12-slim
WORKDIR /app
COPY canary.py ./
COPY fixture/ ./fixture/
USER 65534:65534
ENTRYPOINT ["python", "-I", "-B", "/app/canary.py"]
CMD ["demo"]
