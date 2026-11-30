"""The chat protocol: the checkpoint's chat template copied here as chat_template.jinja (nvidia/GLM-5.3-Flash-FP4-Local
@ 76348dd = zai-org/GLM-5.3-Flash @ 91b6921, unchanged but for one leading comment line naming its license; the license
file beside it, NOTICE lists it), render.py (the template run as Hugging Face runs it, client text marked; its
constants are the template's markers), tokens.py (rendered spans → ids, client text never an added token). The
reasoning split and the tool-call grammar and argument typing of the official parsers (vLLM glm47 reasoning / tool) are
server/chat.py's Parser."""
