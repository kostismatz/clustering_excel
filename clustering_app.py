
import sys
import re
import numpy as np
import pandas as pd

from collections import Counter
from sentence_transformers import SentenceTransformer

from sklearn.preprocessing import StandardScaler, normalize
from sklearn.cluster import MiniBatchKMeans

from sklearn.metrics.pairwise import cosine_similarity
from openpyxl.styles import Font


# =====================================
# USER SETTINGS
# =====================================

N_CLUSTERS = 20

TOTAL_SAMPLE_SIZE = 200

SEMANTIC_THRESHOLD = 0.70

NUMERIC_THRESHOLD = 1.50

MODEL_NAME = (
    "sentence-transformers/"
    "paraphrase-multilingual-MiniLM-L12-v2"
)

INPUT_FILE = "title.combined.xlsx"

OUTPUT_FILE = "clustered_output.xlsx"


# =====================================
# LOAD MODEL
# =====================================

model = SentenceTransformer(MODEL_NAME)


# =====================================
# SAMPLE ALLOCATION
# =====================================

def allocate_samples(cluster_sizes, total_samples):

    n_clusters = len(cluster_sizes)
    total_population = sum(cluster_sizes)

    if total_samples > total_population:
        raise ValueError(
            "Sample size exceeds dataset size."
        )

    if total_samples < n_clusters:
        raise ValueError(
            "TOTAL_SAMPLE_SIZE must be at least "
            "equal to the number of clusters."
        )

    # At least one representative per cluster
    allocation = np.ones(n_clusters, dtype=int)

    remaining = total_samples - n_clusters

    extra = (
        np.array(cluster_sizes, dtype=float)
        / total_population
        * remaining
    )

    allocation += np.floor(extra).astype(int)

    # Distribute remaining slots by largest remainder
    leftovers = total_samples - allocation.sum()

    fractions = extra - np.floor(extra)

    order = np.argsort(-fractions)

    for i in order:
        if leftovers <= 0:
            break

        if allocation[i] < cluster_sizes[i]:
            allocation[i] += 1
            leftovers -= 1

    # Handle possible capacity limits
    while leftovers > 0:

        for i in np.argsort(-np.array(cluster_sizes)):
            if allocation[i] < cluster_sizes[i]:
                allocation[i] += 1
                leftovers -= 1

            if leftovers == 0:
                break

    return allocation


# =====================================
# REPRESENTATIVE SAMPLING
# =====================================

def farthest_point_sampling(
    semantic_matrix,
    numeric_matrix,
    n_samples
):

    n = len(semantic_matrix)

    if n_samples >= n:
        return np.arange(n)

    # Semantic distance
    semantic_similarity = cosine_similarity(
        semantic_matrix
    )

    semantic_distance = 1 - semantic_similarity

    # Numerical distance
    if numeric_matrix.shape[1] > 0:

        diff = (
            numeric_matrix[:, None, :]
            - numeric_matrix[None, :, :]
        )

        numeric_distance = np.sqrt(
            np.mean(diff ** 2, axis=2)
        )

        # Equal contribution from semantic and numeric
        distance = (
            0.5 * semantic_distance
            + 0.5 * (
                numeric_distance
                / (1 + numeric_distance)
            )
        )

    else:

        distance = semantic_distance

    # First representative: closest to cluster centroid
    centroid = semantic_matrix.mean(axis=0)

    centroid = normalize(
        centroid.reshape(1, -1)
    )[0]

    first = np.argmax(
        semantic_matrix @ centroid
    )

    selected = [first]

    # Distance of each case from its nearest representative
    min_distances = distance[:, first].copy()

    while len(selected) < n_samples:

        min_distances[selected] = -1

        next_index = np.argmax(min_distances)

        selected.append(next_index)

        min_distances = np.minimum(
            min_distances,
            distance[:, next_index]
        )

    return np.array(selected)


# =====================================
# COVERAGE CALCULATION
# =====================================

def calculate_coverage(
    semantic_matrix,
    numeric_matrix,
    selected_indices
):

    # Semantic coverage
    similarities = cosine_similarity(
        semantic_matrix,
        semantic_matrix[selected_indices]
    )

    max_similarity = similarities.max(axis=1)

    semantic_covered = (
        max_similarity >= SEMANTIC_THRESHOLD
    )

    semantic_percentage = (
        semantic_covered.mean() * 100
    )

    # Numerical coverage
    if numeric_matrix.shape[1] > 0:

        diff = (
            numeric_matrix[:, None, :]
            - numeric_matrix[selected_indices][None, :, :]
        )

        distances = np.sqrt(
            np.mean(diff ** 2, axis=2)
        )

        min_numeric_distance = distances.min(axis=1)

        numeric_covered = (
            min_numeric_distance <= NUMERIC_THRESHOLD
        )

        numeric_percentage = (
            numeric_covered.mean() * 100
        )

        joint_covered = (
            semantic_covered & numeric_covered
        )

        numeric_distances = min_numeric_distance

    else:

        numeric_covered = np.ones(
            len(semantic_matrix), dtype=bool
        )

        numeric_percentage = np.nan

        joint_covered = semantic_covered

        numeric_distances = np.full(
            len(semantic_matrix), np.nan
        )

    joint_percentage = (
        joint_covered.mean() * 100
    )

    return {
        "semantic_percentage": semantic_percentage,
        "numeric_percentage": numeric_percentage,
        "joint_percentage": joint_percentage,
        "semantic_covered": semantic_covered,
        "numeric_covered": numeric_covered,
        "joint_covered": joint_covered,
        "max_similarity": max_similarity,
        "numeric_distance": numeric_distances
    }


# =====================================
# MAIN PROCESS
# =====================================

def run(file_path):

    df = pd.read_excel(file_path)

    if len(df) < N_CLUSTERS:
        raise ValueError(
            "Dataset must contain at least "
            f"{N_CLUSTERS} rows."
        )

    numeric_cols = (
        df.select_dtypes(include=np.number)
        .columns.tolist()
    )

    text_cols = [
        c for c in df.columns
        if c not in numeric_cols
    ]

    print("Text columns:", text_cols)
    print("Numeric columns:", numeric_cols)

    if not text_cols and not numeric_cols:
        raise ValueError("No usable features found.")

    # =================================
    # NUMERIC FEATURES
    # =================================

    if numeric_cols:

        num_df = df[numeric_cols].copy()

        num_df = num_df.replace(
            [np.inf, -np.inf], np.nan
        )

        num_df = num_df.fillna(
            num_df.median()
        ).fillna(0)

        scaler = StandardScaler()

        numeric_matrix = scaler.fit_transform(
            num_df
        )

    else:

        numeric_matrix = np.empty(
            (len(df), 0)
        )

    # =================================
    # TEXT EMBEDDINGS
    # =================================

    semantic_blocks = []

    for col in text_cols:

        print("Embedding:", col)

        texts = (
            df[col]
            .fillna("")
            .astype(str)
            .tolist()
        )

        emb = model.encode(
            texts,
            batch_size=64,
            show_progress_bar=True,
            normalize_embeddings=True
        )

        semantic_blocks.append(emb)

    if semantic_blocks:

        semantic_matrix = normalize(
            np.mean(semantic_blocks, axis=0)
        )

    else:

        semantic_matrix = np.empty(
            (len(df), 0)
        )

    # =================================
    # CLUSTERING
    # =================================

    feature_blocks = []

    if numeric_matrix.shape[1] > 0:

        feature_blocks.append(numeric_matrix)

    if semantic_matrix.shape[1] > 0:

        feature_blocks.append(semantic_matrix)

    X = normalize(
        np.hstack(feature_blocks)
    )

    print("Feature matrix:", X.shape)

    model_cluster = MiniBatchKMeans(
        n_clusters=N_CLUSTERS,
        batch_size=512,
        random_state=42,
        n_init=10
    )

    df["Cluster_ID"] = (
        model_cluster.fit_predict(X)
    )

    # =================================
    # ALLOCATE SAMPLE PER CLUSTER
    # =================================

    cluster_ids = sorted(
        df["Cluster_ID"].unique()
    )

    cluster_sizes = [
        int((df["Cluster_ID"] == c).sum())
        for c in cluster_ids
    ]

    allocation = allocate_samples(
        cluster_sizes,
        TOTAL_SAMPLE_SIZE
    )

    print("\nSample allocation:")

    for cid, size, sample in zip(
        cluster_ids,
        cluster_sizes,
        allocation
    ):

        print(
            f"Cluster {cid}: "
            f"{sample}/{size}"
        )

    # =================================
    # SELECT REPRESENTATIVES
    # =================================

    df["Sample_Recommended"] = False

    df["Semantic_Similarity"] = np.nan

    df["Numeric_Distance"] = np.nan

    df["Semantic_Covered"] = False

    df["Numeric_Covered"] = False

    df["Joint_Covered"] = False

    cluster_summary = []

    selected_global = []

    for cid, n_samples in zip(
        cluster_ids,
        allocation
    ):

        print(
            f"\nProcessing cluster {cid}"
        )

        indices = np.where(
            df["Cluster_ID"].values == cid
        )[0]

        sem = semantic_matrix[indices]

        num = numeric_matrix[indices]

        selected_local = farthest_point_sampling(
            sem,
            num,
            int(n_samples)
        )

        selected_global_indices = (
            indices[selected_local]
        )

        selected_global.extend(
            selected_global_indices.tolist()
        )

        df.loc[
            selected_global_indices,
            "Sample_Recommended"
        ] = True

        # Coverage within this cluster
        coverage = calculate_coverage(
            sem,
            num,
            selected_local
        )

        df.loc[
            indices,
            "Semantic_Similarity"
        ] = coverage["max_similarity"]

        df.loc[
            indices,
            "Numeric_Distance"
        ] = coverage["numeric_distance"]

        df.loc[
            indices,
            "Semantic_Covered"
        ] = coverage["semantic_covered"]

        df.loc[
            indices,
            "Numeric_Covered"
        ] = coverage["numeric_covered"]

        df.loc[
            indices,
            "Joint_Covered"
        ] = coverage["joint_covered"]

        # Cluster description
        if text_cols:

            texts = " ".join(
                df.iloc[indices][text_cols]
                .fillna("")
                .astype(str)
                .agg(" ".join, axis=1)
                .tolist()
            )

            words = re.findall(
                r"[A-Za-zΑ-Ωα-ω]{3,}",
                texts.upper()
            )

            stopwords = {
                "THE", "AND", "FOR", "WITH",
                "SET", "PACK", "DESIGN",
                "SMALL", "LARGE",
                "OF", "TO", "IN", "ON",
                "ΚΑΙ", "ΤΟ", "ΤΗΝ",
                "ΤΗΣ", "ΓΙΑ", "ΜΕ",
                "ΑΠΟ", "ΣΤΟ", "ΣΤΗ"
            }

            words = [
                w for w in words
                if w not in stopwords
            ]

            top_words = [
                w for w, count
                in Counter(words).most_common(5)
            ]

        else:

            top_words = []

        cluster_name = " / ".join(
            top_words[:3]
        )

        cluster_summary.append({

            "Cluster_ID": cid,

            "Cluster_Name": cluster_name,

            "Business_Description": (
                "Products related to: "
                + ", ".join(top_words)
            ),

            "Total_Items": len(indices),

            "Recommended_Sample": int(n_samples),

            "Population_Coverage_%": round(
                n_samples / len(indices) * 100,
                2
            ),

            "Semantic_Coverage_%": round(
                coverage["semantic_percentage"],
                2
            ),

            "Numeric_Coverage_%": (
                round(
                    coverage["numeric_percentage"],
                    2
                )
                if not np.isnan(
                    coverage["numeric_percentage"]
                )
                else np.nan
            ),

            "Joint_Coverage_%": round(
                coverage["joint_percentage"],
                2
            )

        })

    # =================================
    # GLOBAL COVERAGE
    # =================================

    selected_global = np.array(
        selected_global
    )

    global_coverage = calculate_coverage(
        semantic_matrix,
        numeric_matrix,
        selected_global
    )

    print("\n==============================")
    print("GLOBAL SAMPLING RESULTS")
    print("==============================")

    print(
        "Total population:",
        len(df)
    )

    print(
        "Selected cases:",
        len(selected_global)
    )

    print(
        "Population sampling rate:",
        round(
            len(selected_global) / len(df) * 100,
            2
        ),
        "%"
    )

    print(
        "Semantic coverage:",
        round(
            global_coverage["semantic_percentage"],
            2
        ),
        "%"
    )

    print(
        "Numeric coverage:",
        round(
            global_coverage["numeric_percentage"],
            2
        )
        if not np.isnan(
            global_coverage["numeric_percentage"]
        )
        else "N/A",
        "%"
    )

    print(
        "Joint coverage:",
        round(
            global_coverage["joint_percentage"],
            2
        ),
        "%"
    )

    # =================================
    # EXCEL SUMMARY
    # =================================

    summary_df = pd.DataFrame(
        cluster_summary
    )

    global_summary = pd.DataFrame([{

        "Total_Population": len(df),

        "Total_Selected": len(selected_global),

        "Population_Sampling_Rate_%": round(
            len(selected_global) / len(df) * 100,
            2
        ),

        "Semantic_Coverage_%": round(
            global_coverage["semantic_percentage"],
            2
        ),

        "Numeric_Coverage_%": (
            round(
                global_coverage["numeric_percentage"],
                2
            )
            if not np.isnan(
                global_coverage["numeric_percentage"]
            )
            else np.nan
        ),

        "Joint_Coverage_%": round(
            global_coverage["joint_percentage"],
            2
        )

    }])

    # =================================
    # SAVE EXCEL
    # =================================

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        df.to_excel(
            writer,
            sheet_name="Clustered_Data",
            index=False
        )

        summary_df.to_excel(
            writer,
            sheet_name="Cluster_Summary",
            index=False
        )

        global_summary.to_excel(
            writer,
            sheet_name="Global_Coverage",
            index=False
        )

        # =================================
        # BOLD RECOMMENDED CASES
        # =================================

        ws = writer.sheets["Clustered_Data"]

        recommended_col = (
            df.columns.get_loc(
                "Sample_Recommended"
            ) + 1
        )

        for row_idx in range(2, len(df) + 2):

            if ws.cell(
                row=row_idx,
                column=recommended_col
            ).value:

                for cell in ws[row_idx]:

                    cell.font = Font(
                        name=cell.font.name,
                        size=cell.font.sz,
                        bold=True,
                        italic=cell.font.italic,
                        color=cell.font.color
                    )

    print("\nSaved:", OUTPUT_FILE)


# =====================================
# RUN
# =====================================

if __name__ == "__main__":

    file_path = (
        sys.argv[1]
        if len(sys.argv) > 1
        else INPUT_FILE
    )

    run(file_path)
