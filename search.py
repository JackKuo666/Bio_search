import streamlit as st
import pandas as pd
import os
import numpy as np
from sentence_transformers import SentenceTransformer, models
import torch
from sentence_transformers.quantization import semantic_search_faiss
from pathlib import Path
import time
import doi
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv

# 加载 .env 文件
load_dotenv()

API_URL = (
    "https://api-inference.huggingface.co/models/mixedbread-ai/mxbai-embed-large-v1"
)


HF_TOKEN = os.getenv('HF_TOKEN')
headers = {"Authorization": f"Bearer {HF_TOKEN}"}


def query_hf_api(text, api=API_URL, parameters=None):
    if not parameters:
        payload = {"inputs": text}
    else:
        payload = {
            "inputs": text,
            "parameters": parameters,
        }

    response = requests.post(api, headers=headers, json=payload)

    try:
        response_data = response.json()
    except requests.exceptions.JSONDecodeError:
        st.error("Failed to get a valid response from the server. Please try again later.")
        return {}

    # Prepare an empty placeholder that can be filled if needed
    progress_placeholder = st.empty()

    # Check if the model is currently loading
    if "error" in response_data and "loading" in response_data["error"]:
        estimated_time = response_data.get("estimated_time", 30)  # Default wait time to 30 seconds if not provided
        with progress_placeholder.container():
            st.warning(
                f"Model from :hugging_face: is currently loading. Estimated wait time: {estimated_time:.1f} seconds. Please wait...")

            # Create a progress bar within the container
            progress_bar = st.progress(0)
            for i in range(int(estimated_time) + 5):  # Adding a buffer time to ensure the model is loaded
                # Update progress bar. The factor of 100 is used to convert to percentage completion
                progress = int((i / (estimated_time + 5)) * 100)
                progress_bar.progress(progress)
                time.sleep(1)  # Wait for a second

        # Clear the placeholder once loading is complete
        progress_placeholder.empty()

        st.rerun()  # Rerun the app after waiting

    return response_data


def normalize_embeddings(embeddings):
    """
    Normalizes the embeddings matrix, so that each sentence embedding has unit length.

    Args:
    embeddings (Tensor): The embeddings tensor to normalize.

    Returns:
    Tensor: The normalized embeddings.
    """
    if embeddings.dim() == 1:
        # Add an extra dimension if the tensor is 1-dimensional
        embeddings = embeddings.unsqueeze(0)
    return torch.nn.functional.normalize(embeddings, p=2, dim=1)


def quantize_embeddings(
        embeddings, precision="ubinary", ranges=None, calibration_embeddings=None
):
    """
    Quantizes embeddings to a specified precision using PyTorch and numpy.

    Args:
    embeddings (Tensor): The embeddings to quantize, assumed to be a Tensor.
    precision (str): The precision to convert to.
    ranges (np.ndarray, optional): Ranges for quantization.
    calibration_embeddings (Tensor, optional): Embeddings used for calibration.

    Returns:
    Tensor: The quantized embeddings.
    """
    if precision == "float32":
        return embeddings.float()

    if precision in ["int8", "uint8"]:
        if ranges is None:
            if calibration_embeddings is not None:
                ranges = torch.stack(
                    (
                        torch.min(calibration_embeddings, dim=0)[0],
                        torch.max(calibration_embeddings, dim=0)[0],
                    )
                )
            else:
                ranges = torch.stack(
                    (torch.min(embeddings, dim=0)[0], torch.max(embeddings, dim=0)[0])
                )

        starts, ends = ranges[0], ranges[1]
        steps = (ends - starts) / 255

        if precision == "uint8":
            quantized_embeddings = torch.clip(
                ((embeddings - starts) / steps), 0, 255
            ).byte()
        elif precision == "int8":
            quantized_embeddings = torch.clip(
                ((embeddings - starts) / steps - 128), -128, 127
            ).char()

    elif precision == "binary" or precision == "ubinary":
        embeddings_np = embeddings.numpy() > 0
        packed_bits = np.packbits(embeddings_np, axis=-1)
        if precision == "binary":
            quantized_embeddings = torch.from_numpy(packed_bits - 128).char()
        else:
            quantized_embeddings = torch.from_numpy(packed_bits).byte()

    else:
        raise ValueError(f"Precision {precision} is not supported")

    return quantized_embeddings


def process_embeddings(embeddings, precision="ubinary", calibration_embeddings=None):
    """
    Normalizes and quantizes embeddings from an API list to a specified precision using PyTorch.

    Args:
    embeddings (list or Tensor): Raw embeddings from an external API, either as a list or a Tensor.
    precision (str): Desired precision for quantization.
    calibration_embeddings (Tensor, optional): Embeddings for calibration.

    Returns:
    Tensor: Processed embeddings, normalized and quantized.
    """
    # Convert list to Tensor if necessary
    if isinstance(embeddings, list):
        embeddings = torch.tensor(embeddings, dtype=torch.float32)

    elif not isinstance(embeddings, torch.Tensor):
        st.error(embeddings)
        raise TypeError(
            f"Embeddings must be a list or a torch.Tensor. Message from the server: {embeddings}"
        )

    # Convert calibration_embeddings list to Tensor if necessary
    if isinstance(calibration_embeddings, list):
        calibration_embeddings = torch.tensor(
            calibration_embeddings, dtype=torch.float32
        )
    elif calibration_embeddings is not None and not isinstance(
            calibration_embeddings, torch.Tensor
    ):
        raise TypeError(
            "Calibration embeddings must be a list or a torch.Tensor if provided. "
        )

    normalized_embeddings = normalize_embeddings(embeddings)
    quantized_embeddings = quantize_embeddings(
        normalized_embeddings,
        precision=precision,
        calibration_embeddings=calibration_embeddings,
    )
    return quantized_embeddings.cpu().numpy()


# Helper function to process updates from a specified directory
def process_updates(new_data_directory, updated_embeddings_directory, embedding_size, df_updates_list, embeddings_updates_list):
    new_data_files = sorted(Path(new_data_directory).glob("*.parquet"))
    # print("new_data_files: ", new_data_files)
    for data_file in new_data_files:
        corresponding_embedding_file = Path(updated_embeddings_directory) / (
                data_file.stem + ".npy"
        )

        if corresponding_embedding_file.exists():
            df = pd.read_parquet(data_file)
            new_embeddings = np.load(corresponding_embedding_file, allow_pickle=True)

            # Check if the number of rows in the DataFrame matches the number of rows in the embeddings
            if df.shape[0] != new_embeddings.shape[0]:
                print(
                    f"Shape mismatch for {data_file.name}: DataFrame has {df.shape[0]} rows, embeddings have {new_embeddings.shape[0]} rows. Skipping.")
                continue

            # Check embedding size and adjust if necessary
            if new_embeddings.shape[1] != embedding_size:
                print(f"Skipping {data_file.name} due to embedding size mismatch.")
                continue

            df_updates_list.append(df)
            embeddings_updates_list.append(new_embeddings)
        else:
            print(f"No corresponding embedding file found for {data_file.name}")

    return df_updates_list, embeddings_updates_list


# Load data and embeddings
@st.cache_resource(ttl="1d")
def load_data_embeddings():
    existing_data_path = "data/aggregated_data"
    existing_embeddings_path = "data/aggregated_embed/biorxiv_ubin_embaddings.npy"

    aggregated_data_med_path = Path("data/aggregated_data_med")
    medrxiv_embeddings_path = Path("data/aggregated_embed_med/medrxiv_ubin_embaddings.npy")

    new_data_directory_bio = "data/db_update"
    updated_embeddings_directory_bio = "data/embed_update"

    new_data_directory_med = "data/db_update_med"
    updated_embeddings_directory_med = "data/embed_update_med"



    # Load existing database and embeddings
    df_existing = pd.read_parquet(existing_data_path)
    embeddings_existing = np.load(existing_embeddings_path, allow_pickle=True)
    
    print(f"Existing bio data shape: {df_existing.shape}, Existing bio embeddings shape: {embeddings_existing.shape}")

    # Load existing database and embeddings
    df_existing_med = pd.read_parquet(aggregated_data_med_path)
    embeddings_existing_med = np.load(medrxiv_embeddings_path, allow_pickle=True)

    print(f"Existing med data shape: {df_existing_med.shape}, Existing med embeddings shape: {embeddings_existing_med.shape}")

    # Append new data to existing, handling duplicates as needed
    df_existing = pd.concat([df_existing, df_existing_med])

    # Combine embeddings, ensuring alignment with the DataFrame
    embeddings_existing = (
        np.vstack([embeddings_existing, embeddings_existing_med])
        if embeddings_existing_med.size
        else embeddings_existing
    )

    print(f"Existing data shape: {df_existing.shape}, Existing embeddings shape: {embeddings_existing.shape}")

    # Determine the embedding size from existing embeddings
    embedding_size = embeddings_existing.shape[1]
    # Prepare lists to collect new updates
    df_updates_list = []
    embeddings_updates_list = []

    # Process updates from both BioRxiv and MedArXiv
    df_updates_list, embeddings_updates_list = process_updates(new_data_directory_bio, updated_embeddings_directory_bio, embedding_size, df_updates_list, embeddings_updates_list)
    print("df_updates_list bio: ", len(df_updates_list))
    df_updates_list, embeddings_updates_list = process_updates(new_data_directory_med, updated_embeddings_directory_med, embedding_size, df_updates_list, embeddings_updates_list)
    print("df_updates_list add med: ", len(df_updates_list))

    # Concatenate all updates
    if df_updates_list:
        df_updates = pd.concat(df_updates_list)
    else:
        df_updates = pd.DataFrame()

    if embeddings_updates_list:
        embeddings_updates = np.vstack(embeddings_updates_list)
    else:
        embeddings_updates = np.array([])

    # Append new data to existing, handling duplicates as needed
    df_combined = pd.concat([df_existing, df_updates])

    # Create a mask for filtering
    mask = ~df_combined.duplicated(subset=["title"], keep="last")
    df_combined = df_combined[mask]

    # Combine embeddings, ensuring alignment with the DataFrame
    embeddings_combined = (
        np.vstack([embeddings_existing, embeddings_updates])
        if embeddings_updates.size
        else embeddings_existing
    )

    # Filter the embeddings based on the dataframe unique entries
    embeddings_combined = embeddings_combined[mask]

    print(f"Combind data shape: {df_combined.shape}, Combind embeddings shape: {embeddings_combined.shape}")

    return df_combined, embeddings_combined


def searh_bio_and_med_rxiv(embeddings_unique, df, query="chatgpt", num_to_show=5):
    """
    Perform a semantic search using the provided query and embeddings.
    :param embeddings_unique:
    :param df:
    :param query:
    :param num_to_show:
    :return:
    """
    corpus_index = None
    corpus_precision = "ubinary"

    search_start_time = time.time()
    # query_embedding = model.encode([query], normalize_embeddings=True, precision=corpus_precision)
    embedding_time = time.time()

    raw_embadding = query_hf_api(query)
    query_embedding = process_embeddings(raw_embadding)

    embedding_time_total = time.time() - embedding_time
    print(f"Embedding took {embedding_time_total:.2f} seconds.")

    # Perform the search
    results, search_time, corpus_index = semantic_search_faiss(
        query_embedding,
        corpus_index=corpus_index,
        corpus_embeddings=embeddings_unique if corpus_index is None else None,
        corpus_precision=corpus_precision,
        top_k=num_to_show,  # type: ignore
        calibration_embeddings=None,
        rescore=False,
        rescore_multiplier=4,
        exact=True,
        output_index=True,
    )

    search_end_time = time.time()
    search_duration = search_end_time - search_start_time
    print(f"Search took {search_duration:.2f} seconds.")

    search_df = pd.DataFrame(results[0])

    # Find the minimum and maximum original scores
    min_score = search_df["score"].min()
    max_score = search_df["score"].max()

    # Normalize scores. The best score (min_score) becomes 100%, and the worst score (max_score) gets a value above 0%.
    search_df["score"] = abs(search_df["score"] - max_score) + min_score

    result = []

    # Iterate over each row in the search_df DataFrame
    for index, entry in search_df.iterrows():
        row = df.iloc[int(entry["corpus_id"])]
        # Construct the DOI link
        try:
            doi_link = f"{doi.get_real_url_from_doi(row['doi'])}"
        except:
            doi_link = f'https://www.doi.org/' + row['doi']
        score = search_df["score"][index]
        row_dict = row.to_dict()
        row_dict["score"] = score
        row_dict["doi_link"] = doi_link
        result.append(row_dict)

    return result


if __name__ == "__main__":
    df, embeddings_unique = load_data_embeddings()
    query = ["AI"]
    search_result = searh_bio_and_med_rxiv(embeddings_unique=embeddings_unique, df=df, query=query, num_to_show=5)
    for i in search_result:
        print(i)
        print()
