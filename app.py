"""Flask web interface for the captioning model."""
import logging
import os

from flask import Flask, render_template, request

from captioner.ratelimit import RateLimiter
from captioner.uploads import MAX_BYTES, InvalidImage, preview_data_uri, read_image

log = logging.getLogger(__name__)

SECURITY_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'self'; img-src 'self' data:; base-uri 'none'; "
        "form-action 'self'; frame-ancestors 'none'"
    ),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


def load_captioner():
    try:
        from captioner.model import Captioner
        return Captioner(os.environ.get("MODEL_DIR", "."))
    except Exception:
        log.exception("Could not load the captioning model")
        return None


def create_app(captioner=None):
    """Application factory. Tests pass a fake captioner."""
    app = Flask(__name__)
    # A little headroom above MAX_BYTES for the multipart envelope.
    app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES + 64 * 1024
    model = captioner if captioner is not None else load_captioner()

    limiter = RateLimiter()

    def page(status=200, **context):
        return render_template("index.html", **context), status

    @app.get("/")
    def index():
        return page()

    @app.post("/")
    def caption():
        if not limiter.allow(request.remote_addr):
            return page(429, error="Too many requests. Wait a minute and try again.")
        upload = request.files.get("image")
        try:
            image = read_image(upload.read() if upload else b"")
        except InvalidImage as error:
            return page(400, error=str(error))
        if model is None:
            return page(503, error="The model is not available. Check the server log.")
        try:
            text = model.caption(image)
        except Exception:
            log.exception("Captioning failed")
            return page(500, error="Could not caption this image.")
        if not text:
            return page(error="The model could not describe this image.",
                        preview=preview_data_uri(image))
        return page(caption=text, preview=preview_data_uri(image))

    @app.get("/health")
    def health():
        ready = model is not None
        return {"model_loaded": ready}, 200 if ready else 503

    @app.errorhandler(413)
    def too_large(_error):
        return page(413, error="The image is larger than 5 MB.")

    @app.after_request
    def add_headers(response):
        response.headers.update(SECURITY_HEADERS)
        return response

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
