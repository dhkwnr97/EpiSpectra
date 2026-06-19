import pandas as pd
from alphagenome.models import dna_client
from dotenv import load_dotenv

from epispectra.alphagenome.client import AlphaGenomeClient

load_dotenv()

client = AlphaGenomeClient()
model = dna_client.create(client._api_key)

print(client)

metadata = model.output_metadata()

dfs = []

for modality in [
    "rna_seq",
    "atac",
    "chip_histone",
    "contact_maps",
]:
    df = getattr(metadata, modality)

    cols = [
        c
        for c in [
            "ontology_curie",
            "biosample_name",
            "biosample_type",
            "gtex_tissue",
        ]
        if c in df.columns
    ]

    tmp = df[cols].drop_duplicates().assign(modality=modality)

    dfs.append(tmp)

all_samples = pd.concat(dfs).drop_duplicates()

# save CSV
all_samples.to_csv("alphagenome_biosamples.csv", index=False)

print(all_samples.sort_values(["biosample_type", "biosample_name"]).to_string(index=False))
