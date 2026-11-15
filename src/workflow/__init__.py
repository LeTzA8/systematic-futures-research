"""Orchestration of the existing engines.

``src.workflow`` runs Research and then Automation as one pipeline without merging them: the pipeline only starts each engine,
hands the frozen Research candidates from one to the other, and remembers where it is.
"""
