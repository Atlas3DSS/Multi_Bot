# Agents

## George (Gemini 3)
- Uses `gemini-3-pro-preview` for chat, falling back to `gemini-3-pro-image-preview` when prompts clearly ask for visuals or include inline knobs like `--ar 16:9`.
- Image outputs are pulled directly from the API response and uploaded to Discord while George drops a terse caption in-character.
- Supports canvas tweaks by passing any supplied reference images along with the user’s new instructions; no persistent session bookkeeping is required.
- Thinking level defaults to HIGH but respects inline `[[thinking:low]]` directives for faster, low-latency replies.
