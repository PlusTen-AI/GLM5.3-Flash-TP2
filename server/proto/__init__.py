"""The chat protocol. MODEL: the checkpoint's chat template copied here as chat_template.jinja (unchanged but for one
leading comment line naming its license; the license file beside it, NOTICE lists it), render.py (the template run as
Hugging Face runs it, client text marked; its MODEL: constants are the template's markers), tokens.py (rendered spans
→ ids, client text never an added token) and the tool-call argument typing of the model's official tool parser."""
