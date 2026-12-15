"""The chat protocol: the checkpoint's chat template copied here as chat_template.jinja (nvidia/GLM-5.3-Flash-FP4-Local
@ 76348dd = zai-org/GLM-5.3-Flash @ 91b6921, unchanged but for one leading comment line naming its license; the license
file beside it, NOTICE lists it), render.py (common: the template run as Hugging Face runs it, client text marked; the
template's markers are server/chat_model.py's), tokens.py (common: rendered spans → ids, client text never an added
token), stream.py (common: the detokeniser, tool-call events), glm47.py (common: the template's markers, efforts and
the Parser — the reasoning split and the tool-call grammar and argument typing of the official parsers, vLLM glm47
reasoning / tool — which server/chat_model.py takes)."""
