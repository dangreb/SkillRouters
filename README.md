# Skill Routers (alpha)

A Skill Router decides, for each user message, whether an AI agent should load one skill, and which: one skill or
silence, with silence as the default. This package couples the router to an agent harness. The first harness is
[Hermes Agent](https://github.com/NousResearch/hermes-agent); the first mode is **Shadow**, which records what the
router would offer and never changes the agent's turn.

Design: [docs/design.md](docs/design.md).

> [!WARNING]
> ### Development in early-stages  
> If you're reading this  
> the repository went Public by mistake,  
> Please came back soon!  

## Develop

```
uv sync
uv run pytest
```

## Try it in Hermes (shadow mode)

Install the package into the Python environment Hermes runs in, enable the plugin, and point it at your
inference server (Triton with Qwen3-Embedding-4B and Qwen3-Reranker-4B):

```
uv pip install -e <path to this repo> --python <hermes python>
hermes plugins enable skill-routers
hermes config set plugins.entries.skill-routers.settings.ca_file <path to CA bundle>
```

The journal goes to `<hermes home>/plugin-data/skill-routers/journal/`. It never stores message text.
