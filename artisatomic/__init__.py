"""Build an ARTIS atomic database from published atomic data sets.

Each data source has its own reader module, for example readadasdata.py or groundstatesonlynist.py.
This package selects a handler for each ion, calls
it, and writes the combined result to adata.txt, compositiondata.txt, transitiondata.txt and
phixsdata_v2.txt.
"""
