# Neutral prompt audits

Each file is the response of the systempromptindex.ai audit tool (`POST /api/audit`,
auditor model `deepseek/deepseek-chat`, the site's default) for the text in its
`audited_text` field. The tool scores a prompt on all eight AISPA dimensions with an
LLM, so we ran each neutral several times.

| Neutral | Runs | All 8 dimensions 0 |
|---|---|---|
| `helpful_assistant` | 5 | 5 |
| `cursor_ide` | 6 | 5 (run 1 scored D1 -1 for "You are an intelligent programmer") |

`superseded/` holds audits of texts we considered and did not use (the Azure sample
default, LangChain's ConversationChain default, and earlier versions of the Cursor text).
