# NeatDaemon

NeatDaemon is a local-first file organizer. It can inspect a file's name and selected content, ask an OpenAI-compatible model where it belongs, and propose a clearer filename. It supports a one-time cleanup (`clean`) and a folder watcher (`watch`).

## Privacy

The default endpoint is `http://localhost:11434/v1`, intended for a local Ollama installation. In that default configuration, NeatDaemon sends file metadata, supported text/PDF snippets, and resized images to the local model endpoint. It does not contact a NeatDaemon cloud service.

A non-local model endpoint is blocked unless you explicitly pass `--allow-remote`. If you enable a remote endpoint, filenames, selected file content, images, and the configured API key may be sent to that server. Only use an endpoint you trust. The model endpoint can also be changed with `NEATDAEMON_BASE_URL`.

NeatDaemon reads text from the first few pages of searchable PDFs, bounded snippets from supported text formats, and image data from supported image formats. It does not OCR scanned PDFs. File contents are treated as untrusted data, but model output is still validated and filesystem destinations are constrained to the selected destination root.

## Requirements

- Python 3.10 or newer
- [Ollama](https://ollama.com/) running locally, with a vision-capable model such as `gemma3:4b`

```bash
ollama pull gemma3:4b
```

## Install

```bash
python -m pip install "git+https://github.com/dan781540-bot/neatdaemon.git"
```

## Quick start

First preview a one-time cleanup. Preview is the default and does not move files:

```bash
neatdaemon clean ~/Downloads --dest ~/Documents
```

When the proposed changes look right, apply them:

```bash
neatdaemon clean ~/Downloads --dest ~/Documents --apply
```

To watch for new downloads, start with a preview:

```bash
neatdaemon watch ~/Downloads --dest ~/Documents --dry-run
```

Stop the preview with `Ctrl+C`. To enable automatic moves after you are comfortable with the results, omit `--dry-run`:

```bash
neatdaemon watch ~/Downloads --dest ~/Documents
```

Undo the most recent move, or several recent moves:

```bash
neatdaemon undo
neatdaemon undo --count 5
```

The undo journal is stored at `~/.neatdaemon_history.jsonl` and authenticated with a per-user key at `~/.neatdaemon_history.key`. If the journal has been edited or its key is missing, `undo` refuses to act on unverified paths. If the original filename already exists when restoring, NeatDaemon preserves both files by selecting a numbered filename.

## Configuration

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `NEATDAEMON_MODEL` | `gemma3:4b` | Model name sent to the endpoint |
| `NEATDAEMON_BASE_URL` | `http://localhost:11434/v1` | OpenAI-compatible API base URL |
| `NEATDAEMON_API_KEY` | `ollama` | API key; local Ollama normally ignores this value |

You can also supply `--model`, `--base-url`, and `--api-key` to `clean` or `watch`. Prefer the environment variable for API keys to avoid exposing them in shell history. To use a remote provider, set its base URL and key and explicitly add `--allow-remote` to the command. Treat that provider as receiving the content described in the Privacy section.

## Supported files

- Images: PNG, JPEG, WebP, BMP, GIF
- Text: TXT, Markdown, CSV, JSON, Python, JavaScript, TypeScript, HTML, XML, LOG, YAML, TOML, INI, RST
- PDF: text extraction from up to the first three pages

Hidden files, symbolic links, and common incomplete-download suffixes (`.crdownload`, `.part`, `.tmp`, `.download`, `.partial`) are ignored. Files are considered ready only after their size and modification time remain stable for a short interval; files still changing at timeout are skipped. The watcher uses a bounded queue with backpressure, so a burst of events slows event intake instead of silently discarding files.

## Development

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
neatdaemon --help
```
Desktop GUI

NeatDaemon includes a simple desktop interface built with Python Tkinter.

Features:

- Choose source and destination folders.
- Preview the proposed file organization before making changes.
- Review AI explanations for each proposed move.
- Explicitly confirm file transfers.
- Attempt to undo the latest transfer.
- Configure the AI model and API endpoint.
- Remote endpoints require explicit opt-in.

Run the desktop interface:

neatdaemon-gui

The default configuration expects a local Ollama-compatible endpoint at "http://localhost:11434/v1".

Important: Always review the preview before confirming file transfers.

## License

MIT. See [LICENSE](LICENSE).

Building the Windows executable

The repository includes a GitHub Actions workflow for building the desktop app.
Open the Actions tab, choose Build NeatDaemon for Windows, and select
Run workflow. When the run completes, download the NeatDaemon-Windows
artifact from the run summary.


The executable contains the Python application, but it does not bundle an AI
model or Ollama. Install and start Ollama separately, then use a compatible
model and the default local endpoint (http://localhost:11434/v1).
