# Tommy model selection

Tommy's text path uses xAI's OpenAI-compatible Responses API. The effective
model is read from `TOMMY_MODEL`; the code fallback is `grok-4.6`.

Production was moved from `grok-4.5` to `grok-4.6` on 2026-08-12. xAI's model
catalog describes `grok-4.6` as the canonical alias for the latest stable 4.6
release. A dated model slug would remain pinned, while `grok-4.6-latest` may
move ahead of the stable alias. Keep production on `grok-4.6` unless an
operator explicitly requests the less-conservative latest channel.

Before deployment, the production API key listed `grok-4.6` as available and
Tommy's exact Responses API request—including his existing web search, X
search, function-tool, non-persistence, and encrypted-reasoning fields—returned
the requested sentinel from served model `grok-4.6`.

Image generation remains independently configured by `TOMMY_IMAGE_MODEL` and
was not changed.
