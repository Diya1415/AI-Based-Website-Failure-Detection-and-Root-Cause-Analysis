import ollama

MODEL_NAME = "llama3.2:1b"

client = ollama.Client(
    host="http://127.0.0.1:11434",
    timeout=300
)


def generate_response(prompt, format_json=False):
    """Generate a response from the locally running Ollama model."""
    try:
        chat_args = {
            "model": MODEL_NAME,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"num_ctx": 2048, "num_predict": 500}
        }
        if format_json:
            chat_args["format"] = "json"

        response = client.chat(**chat_args)
        return response["message"]["content"]

    except Exception as exc:
        return f"Error connecting to Ollama: {exc}"
