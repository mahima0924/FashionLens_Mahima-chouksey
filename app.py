# app.py (corrected)
import streamlit as st

st.set_page_config(
    page_title="Fashion Recommender",
    layout="wide",

)

import os, json, time, csv, random
from io import BytesIO
from typing import List, Dict, Any, Tuple

import numpy as np
from PIL import Image
import functools
import streamlit as st

import pinecone
import torch
from transformers import CLIPProcessor, CLIPModel
from PIL import Image

# --- Pinecone Init (reuse your setup) ---
pc = pinecone.Pinecone(api_key="pcsk_3P1ayg_2kSb11CXpUc1mzk7LK73dpMebgfpWRbFB2Ub9QH6YNzPubjR2ggdsZeES5nA764")
index = pc.Index("fashion-recommender")

def extract_embedding_from_image(uploaded_img):
    """Take a PIL.Image and return CLIP embedding as a list."""
    try:
        # Load cached CLIP model/processor
        model, processor = load_clip_model()
        # Process image using transformers CLIP processor
        inputs = processor(images=uploaded_img.convert("RGB"), return_tensors="pt").to(model.device)

        with torch.no_grad():
            # Get image features using transformers CLIP model
            image_features = model.get_image_features(**inputs)
            # Normalize the features
            image_features = image_features / image_features.norm(dim=1, keepdim=True)

        return image_features.detach().cpu().numpy().flatten().tolist()
    except Exception as e:
        print(f"[ERROR] extract_embedding_from_image failed: {e}")
        return None

def retrieve_generated_outfits(uploaded_img, top_k=5, occasion_filter=None):
    """
    Query Pinecone for visually similar outfits (real or generated).
    Optionally filter by occasion. Returns a list of matches.
    """
    try:
        # --- Get CLIP embedding ---
        query_vector = extract_embedding_from_image(uploaded_img)
        if query_vector is None or len(query_vector) == 0:
            print("❌ No embedding generated for image")
            return []

        # --- Build query ---
        query_kwargs = {
            "vector": query_vector,
            "top_k": top_k,
            "include_metadata": True
        }
        if occasion_filter:
            query_kwargs["filter"] = {"occasion": {"$eq": occasion_filter}}

        # --- Query Pinecone ---
        results = index.query(**query_kwargs)

        # --- Parse matches ---
        matches = []
        for match in results.get("matches", []):
            meta = match.get("metadata", {})
            matches.append({
                "id": match.get("id", ""),
                "score": match.get("score", 0),
                "source": meta.get("source", "unknown"),
                "file_path": meta.get("file_path", ""),
                "occasion": meta.get("occasion", "N/A")
            })

        return matches

    except Exception as e:
        print(f"Error in retrieve_generated_outfits: {e}")
        return []




def safe_open_image(path):
    """Safely open an image and convert to RGB, return None if fails."""
    try:
        return Image.open(path).convert("RGB")
    except Exception as e:
        print(f"Image exists but couldn't open: {path}, error: {e}")
        return None

# attribute models
from keras.models import load_model
from keras.losses import Huber

# from tensorflow.keras.models import load_model
# from tensorflow.keras.losses import Huber

import torch
import torch.nn as nn
import torchvision.models as models_torch
import torchvision.transforms as T

# CLIP & KNN
from transformers import CLIPProcessor, CLIPModel
from sklearn.neighbors import NearestNeighbors
from tqdm import tqdm
from random import sample

import sys, site, pprint
print("RUNNING PYTHON:", sys.executable)
pprint.pprint(site.getsitepackages())
# -----------------------
# CONFIG
# -----------------------
# Project-relative models directory
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
MODELS_DIR = os.path.join(ROOT_DIR, "models")
OUTFIT_IMAGES_DIR = os.path.join(MODELS_DIR, "extracted_images")
PATH_LABELS_JSON = os.path.join(MODELS_DIR, "labels_map.json")
OUTFIT_META_PATH = os.path.join(MODELS_DIR, "extracted_images_metadata_new_pavithra.json")
FEEDBACK_CSV = os.path.join(MODELS_DIR, "user_feedback.csv")

# attribute model files (update if needed)
PATH_KERAS_MODELS = {
    "hair_type": os.path.join(MODELS_DIR, "hair_type_mobilenetv2_best.h5"),
    "height": os.path.join(MODELS_DIR, "height_classification_model_improved.keras"),
    "skin_tone": os.path.join(MODELS_DIR, "skin_tone_cnn_faces.h5"),
}
PATH_OCCASION_PTH = os.path.join(MODELS_DIR, "occasion_model_5class.pth")
PATH_OCCASION_ALT = os.path.join(MODELS_DIR, "mobilenetv2_ensemble.pth")
PATH_BODY_SHAPE_PTH = os.path.join(MODELS_DIR, "body_shape_new.pth")

EMBED_PATH = os.path.join(MODELS_DIR, "image_embeddings.npy")
FILES_PATH = os.path.join(MODELS_DIR, "image_files.json")

CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OCCASION_MAP = {
    "0": "Casual",
    "1": "Date Night",
    "2": "Festive",
    "3": "Wedding",
    "4": "Work",
}

ADMIN_PASSWORD = os.environ.get("ZENITH_ADMIN_PASSWORD", "admin123")

# -----------------------
# helpers
# -----------------------
def huber_loss(y_true, y_pred):
    return Huber()(y_true, y_pred)

def safe_exists(p: str) -> bool:
    try:
        return os.path.exists(p)
    except Exception:
        return False

def list_image_files(folder: str) -> List[str]:
    if not os.path.isdir(folder):
        return []
    return sorted([os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp"))])

# -----------------------
# labels_map
# -----------------------
labels_map = {}
if safe_exists(PATH_LABELS_JSON):
    try:
        with open(PATH_LABELS_JSON, "r", encoding="utf-8") as f:
            labels_map = json.load(f)
    except Exception:
        labels_map = {}

# -----------------------
# load keras / occasion models (unchanged)
# -----------------------
@st.cache_resource
def load_keras_models():
    loaded = {}
    for key, p in PATH_KERAS_MODELS.items():
        if safe_exists(p):
            custom = {"huber_loss": huber_loss} if key in ("age", "height") else {}
            try:
                loaded[key] = load_model(p, custom_objects=custom, compile=False)
            except Exception as e:
                st.warning(f"[Keras] Failed to load {key} from {p}: {e}")
        else:
            st.info(f"[Keras] Path not found for '{key}': {p}")
    return loaded

@st.cache_resource
def load_occasion_model():
    num_classes = 5
    m = models_torch.mobilenet_v2(weights=None)
    num_features = m.classifier[1].in_features
    m.classifier[1] = nn.Linear(num_features, num_classes)
    p = PATH_OCCASION_PTH if safe_exists(PATH_OCCASION_PTH) else (PATH_OCCASION_ALT if safe_exists(PATH_OCCASION_ALT) else None)
    if p:
        try:
            m.load_state_dict(torch.load(p, map_location="cpu"))
        except Exception as e:
            st.warning(f"[Torch] Failed to load occasion weights from {p}: {e}")
    else:
        st.info("[Torch] occasion .pth not found; continuing without occasion model weights.")
    m.to(DEVICE)
    m.eval()
    return m

@st.cache_resource
def load_body_shape_torch_model():
    if not safe_exists(PATH_BODY_SHAPE_PTH):
        st.info(f"[Torch] body_shape .pth not found at {PATH_BODY_SHAPE_PTH}")
        return None
    try:
        from torchvision import models as torchvision_models
        m = torchvision_models.efficientnet_b0(weights=None)
        m.classifier[1] = torch.nn.Linear(1280, 5)
        m.load_state_dict(torch.load(PATH_BODY_SHAPE_PTH, map_location="cpu"))
        m.eval()
        st.success("[Torch] Body shape model loaded successfully!")
        return m
    except Exception as e:
        st.warning(f"[Torch] Failed to load body shape model: {e}")
        return None

        keys = list(state.keys())
        arch = "mobilenet"
        for k in keys[:100]:
            if k.startswith("efficientnet") or k.startswith("fc1") or k.startswith("fc2") or "efficientnet.features" in k:
                arch = "efficientnet"
                break

        num_classes = max(len(labels_map.get("body_shape", {})), 2)
        m = None

        if arch == "efficientnet":
            try:
                # Initialize with pretrained weights first
                m = models_torch.efficientnet_b0(weights=models_torch.EfficientNet_B0_Weights.IMAGENET1K_V1)
                
                in_feats = None
                if hasattr(m, "classifier") and isinstance(m.classifier, (list, tuple)) is False:
                    in_feats = m.classifier[1].in_features if isinstance(m.classifier, torch.nn.Sequential) else None
                if in_feats is None:
                    for module in m.classifier.modules():
                        if isinstance(module, nn.Linear):
                            in_feats = module.in_features
                            break
                if in_feats is None:
                    raise RuntimeError("Couldn't determine EfficientNet classifier in_features")
                # Initialize the new classifier with better statistics for separation
                final_linear = nn.Linear(in_feats, num_classes)
                # Initialize weights with a larger standard deviation for better class separation
                nn.init.normal_(final_linear.weight, mean=0.0, std=0.02)
                # Initialize bias with small random values instead of zeros
                nn.init.uniform_(final_linear.bias, -0.05, 0.05)
                m.classifier[1] = final_linear
                st.write(f"[DEBUG] Initialized new classifier layer with {in_feats} -> {num_classes}")
            except Exception as e:
                st.warning(f"[Torch] efficientnet_b0 construction failed: {e}. Will try MobileNetV2 fallback.")
                # Initialize MobileNetV2 with pretrained weights as fallback
                m = models_torch.mobilenet_v2(weights=models_torch.MobileNet_V2_Weights.IMAGENET1K_V1)
                in_feats = m.classifier[1].in_features
                final_linear = nn.Linear(in_feats, num_classes)
                nn.init.normal_(final_linear.weight, mean=0.0, std=0.01)
                nn.init.zeros_(final_linear.bias)
                m.classifier[1] = final_linear
        else:
            # Initialize MobileNetV2 with pretrained weights
            m = models_torch.mobilenet_v2(weights=models_torch.MobileNet_V2_Weights.IMAGENET1K_V1)
            in_feats = m.classifier[1].in_features
            final_linear = nn.Linear(in_feats, num_classes)
            nn.init.normal_(final_linear.weight, mean=0.0, std=0.01)
            nn.init.zeros_(final_linear.bias)
            m.classifier[1] = final_linear

            # Try to load the state dict
            try:
                m.load_state_dict(state, strict=False)
            except Exception as e_load:
                st.error(f"[Torch] State dict load failed: {e_load}")
                return None        # Set model to evaluation mode and move to device
        m.to(DEVICE)
        m.eval()
        return m

    except Exception as e:
        st.warning(f"[Torch] Failed to build/load body_shape model from {PATH_BODY_SHAPE_PTH}: {e}")
        return None

keras_models = load_keras_models()
occasion_model = load_occasion_model()
body_shape_torch_model = load_body_shape_torch_model()

# -----------------------
# preprocessing & predictions (unchanged)
# -----------------------
def preprocess_for_keras(img: Image.Image, target_size=(224,224)):
    if img.mode != "RGB":
        img = img.convert("RGB")
    img = img.resize(target_size)
    arr = np.array(img).astype("float32") / 255.0
    return np.expand_dims(arr, axis=0)

torch_transform = T.Compose([T.Resize((224,224)), T.ToTensor()])

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()

def topk_from_probs(probs: np.ndarray, k: int = 3):
    idx = np.argsort(probs)[-k:][::-1]
    return [(int(i), float(probs[i])) for i in idx]

def predict_keras(model, img: Image.Image, model_type: str, target_size=(224,224), top_k=3):
    x = preprocess_for_keras(img, target_size)
    preds = model.predict(x)
    preds = np.squeeze(preds)
    if np.ndim(preds) == 0:
        return [{"label":"value","score":float(preds)}]
    if preds.sum() <= 1.0 and np.all(preds >= 0) and preds.max() <= 1.0:
        probs = preds
    else:
        probs = softmax(preds)
    top = topk_from_probs(probs, k=min(top_k, len(probs)))
    out = []
    for idx, score in top:
        label = labels_map.get(model_type, {}).get(str(idx), f"idx_{idx}") if labels_map else f"idx_{idx}"
        out.append({"label": label, "index": idx, "score": round(score,4)})
    return out

def predict_torch(model, img: Image.Image, model_type: str, top_k=3):
    # Ensure input is valid
    if img.mode != "RGB":
        img = img.convert("RGB")
    
    tensor = torch_transform(img).unsqueeze(0)
    tensor = tensor.to(DEVICE)
    
    with torch.no_grad():
        # Forward pass
        out = model(tensor)
        
        # Squeeze and flatten to 1D if needed
        if hasattr(out, "squeeze"):
            out = out.squeeze()
        
        if out.ndim > 1:
            out = out.flatten()
        
        if out.ndim == 0:
            out = out[None]
        
        # Apply softmax for probabilities
        probs = torch.softmax(out, dim=0).cpu().numpy()
    
    # Safety check for invalid probabilities
    if not np.isfinite(probs).all() or np.sum(probs) == 0:
        probs = np.ones_like(probs) / len(probs)
    
    # Get top-k predictions
    top = topk_from_probs(probs, k=min(top_k, len(probs)))
    mapped = []
    for idx, score in top:
        label = labels_map.get(model_type, {}).get(str(idx), f"idx_{idx}") if labels_map else f"idx_{idx}"
        mapped.append({"label": label, "index": idx, "score": round(score,4)})
    
    return mapped

# -----------------------
# CLIP embedding + index
# -----------------------
@st.cache_resource
def load_clip_model():
    model = CLIPModel.from_pretrained(CLIP_MODEL_NAME).to(DEVICE)
    processor = CLIPProcessor.from_pretrained(CLIP_MODEL_NAME)
    return model, processor

@st.cache_resource
def load_or_build_embeddings():
    """
    Loads existing embeddings if valid, otherwise rebuilds them from scratch.
    Guarantees return: (np.ndarray, List[str]).
    """
    files = list_image_files(OUTFIT_IMAGES_DIR)
    if not files:
        return np.zeros((0, 512), dtype=np.float32), []

    if safe_exists(EMBED_PATH) and safe_exists(FILES_PATH):
        try:
            # Load previously saved metadata
            with open(FILES_PATH, "r", encoding="utf-8") as f:
                saved_files = json.load(f)

            # Load embeddings
            embs = np.load(EMBED_PATH, allow_pickle=False)

            # Validate embeddings
            if isinstance(embs, np.ndarray) and embs.shape[0] == len(saved_files):
                # resolve to full paths if needed
                resolved = []
                for p in saved_files:
                    if os.path.isabs(p) and os.path.exists(p):
                        resolved.append(p)
                    else:
                        candidate = os.path.join(OUTFIT_IMAGES_DIR, os.path.basename(p))
                        resolved.append(candidate)
                return embs, resolved
            else:
                st.warning("Embedding file mismatch or invalid. Rebuilding embeddings...")

        except Exception as e:
            st.warning(f"Error loading embeddings: {e}. Rebuilding...")

    # --- Rebuild from scratch ---
    clip_model, clip_processor = load_clip_model()
    embs_list = []

    for path in files:
        try:
            pil = Image.open(path).convert("RGB")
            # clip_processor returns a BatchEncoding with .to(device)
            inputs = clip_processor(images=pil, return_tensors="pt").to(clip_model.device)
            with torch.no_grad():
                emb = clip_model.get_image_features(**inputs).cpu().numpy()[0]
            embs_list.append(emb)
        except Exception as e:
            st.error(f"Failed to embed {path}: {e}")
            embs_list.append(np.zeros((512,), dtype=np.float32))

    embs = np.stack(embs_list, axis=0)

    # Save safely (store full paths for consistency)
    np.save(EMBED_PATH, embs)
    with open(FILES_PATH, "w", encoding="utf-8") as f:
        json.dump(files, f, indent=2)

    return embs, files


@st.cache_resource
def build_knn_index(embs: np.ndarray):
    if embs.shape[0] == 0:
        return None
    # choose n_neighbors smaller than samples if needed
    n_neighbors = min(9, max(1, embs.shape[0]))
    knn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine").fit(embs)
    return knn

# -----------------------
# metadata loader with flexible format
# -----------------------
def load_extracted_images_metadata(path=OUTFIT_META_PATH):
    """
    Supported formats:
    1) filename -> list of occasion indices (old style)
       "img1.jpg": ["2","8"]
    2) filename -> dict of tags
       "img1.jpg": {"occasions":["2","8"], "body_shape":["hourglass"], "skin_tone":["dusky"], ...}
    Returns mapping filename -> dict(tags->set(values as strings))
    """
    if not safe_exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        normalized = {}
        for k, v in raw.items():
            k = str(k)
            if isinstance(v, dict):
                normalized[k] = {tk: set(str(x) for x in tv) for tk, tv in v.items()}
            elif isinstance(v, list):
                normalized[k] = {"occasions": set(str(x) for x in v)}
            else:
                normalized[k] = {}
        return normalized
    except Exception as e:
        st.warning(f"Couldn't load extracted_images_metadata.json: {e}")
        return {}

extracted_meta = load_extracted_images_metadata()

# -----------------------
# embed + recommend (occasion-aware) + attribute-based recommend
# -----------------------
def embed_pil_image(pil_img: Image.Image, clip_model, clip_processor):
    """
    Returns a normalized float32 1-D embedding for the input PIL image.
    """
    # ensure we move inputs to the same device as the model (BatchEncoding supports .to)
    inputs = clip_processor(images=pil_img, return_tensors="pt").to(clip_model.device)
    with torch.no_grad():
        # CORRECT USAGE: pass the tensor(s) as keyword args, not wrapped in a python dict
        feat = clip_model.get_image_features(pixel_values=inputs["pixel_values"])
        feat = feat / feat.norm(dim=-1, keepdim=True)
    return feat.cpu().numpy().squeeze().astype(np.float32)

def recommend_by_image(pil_img: Image.Image, embs: np.ndarray, files: List[str], knn, clip_model, clip_processor, topk=6, min_sim=0.12, occasion_filter: str = None, meta: Dict[str,dict] = None):
    if embs.shape[0] == 0 or not files:
        return []
    q = embed_pil_image(pil_img, clip_model, clip_processor).reshape(1,-1)
    # Request a larger candidate pool when filtering by occasion to increase chances of matches
    base_neighbors = knn.n_neighbors if hasattr(knn, "n_neighbors") else topk
    if occasion_filter:
        neighbors_to_request = min(embs.shape[0], max(topk * 50, base_neighbors * 10, 200))
    else:
        neighbors_to_request = max(topk * 3, base_neighbors)
    dists, idxs = knn.kneighbors(q, n_neighbors=neighbors_to_request)
    results = []
    for dist, idx in zip(dists[0], idxs[0]):
        sim = 1.0 - float(dist)
        # Be permissive if an occasion filter is requested
        if not occasion_filter and sim < min_sim:
            continue
        fn = os.path.basename(files[idx])
        # occasion filter
        if occasion_filter and meta:
            file_meta = meta.get(fn, {})
            occs = file_meta.get("occasions", set())
            if not occs or str(occasion_filter) not in occs:
                continue
        results.append({"file": fn, "score": round(sim,4), "path": files[idx]})
        if len(results) >= topk:
            break
    return results

def recommend_by_attributes(manual_attrs: Dict[str,str], embs: np.ndarray, files: List[str], topk=6, occasion_filter: str = None, meta: Dict[str,dict] = None):
    """
    Find images whose metadata tags match manual_attrs. Score by number of matched attributes.
    manual_attrs: { "body_shape":"Hourglass", "skin_tone":"Dusky", ... }
    meta: mapping filename -> { tag: set(values) }
    """
    if embs.shape[0] == 0 or not files:
        return []
    scored = []
    for fullpath in files:
        fn = os.path.basename(fullpath)
        file_meta = meta.get(fn, {})
        if occasion_filter:
            occs = file_meta.get("occasions", set())
            if occs and str(occasion_filter) not in occs:
                continue  # skip if occasion available but doesn't match
        match_count = 0
        total_relevant = 0
        for tkey, tval in manual_attrs.items():
            if tval is None:
                continue
            total_relevant += 1
            # check in file_meta ignoring case
            fm_values = set(v.lower() for v in file_meta.get(tkey, set()))
            if str(tval).lower() in fm_values:
                match_count += 1
        # if metadata exists and there was at least one match (or zero but no metadata), add
        if file_meta:
            if match_count > 0:
                scored.append((fullpath, match_count, total_relevant))
        else:
            # no metadata: skip for attribute-based search
            pass
    # sort by match ratio desc then by match_count
    scored_sorted = sorted(scored, key=lambda x: (x[1]/(x[2] if x[2] else 1), x[1]), reverse=True)
    results = []
    for fn, mcount, _ in scored_sorted[:topk]:
        results.append({"file": os.path.basename(fn), "score": round(mcount,3), "path": fn})
    return results

# -----------------------
# Re-ranking by attributes
# -----------------------
def compute_attribute_match_score(file_meta: Dict[str, Any], target_attrs: Dict[str, Any], keys=("body_shape","hair_type","height","skin_tone","age")) -> Tuple[int,int,float]:
    if not target_attrs:
        return 0, 0, 0.0
    matches = 0
    total_available = 0
    for k in keys:
        # Only score attributes that exist for this image in metadata
        fm_raw = file_meta.get(k) if file_meta else None
        if not fm_raw:
            continue
        val = target_attrs.get(k)
        if val is None:
            continue
        total_available += 1
        fm_values = set(v.lower() for v in fm_raw)
        if str(val).lower() in fm_values:
            matches += 1
    ratio = (matches / total_available) if total_available else 0.0
    return matches, total_available, ratio

def rerank_by_attributes(recs: List[Dict[str, Any]], meta: Dict[str, dict], target_attrs: Dict[str, Any], weight_visual: float = 0.7, weight_attr: float = 0.3, strict_min_matches: int = 0) -> List[Dict[str, Any]]:
    if not recs:
        return recs
    reranked = []
    for r in recs:
        fn = r.get("file")
        fm = meta.get(fn, {}) if meta else {}
        matches, total, ratio = compute_attribute_match_score(fm, target_attrs)
        if strict_min_matches and matches < strict_min_matches:
            continue
        visual = float(r.get("score", 0.0))
        final_score = weight_visual * visual + weight_attr * float(ratio)
        r2 = dict(r)
        r2["attr_matches"] = matches
        r2["attr_total"] = total
        r2["attr_ratio"] = round(ratio, 4)
        r2["final_score"] = round(final_score, 4)
        reranked.append(r2)
    # sort by final_score desc, then visual score
    reranked.sort(key=lambda x: (x.get("final_score", 0.0), x.get("score", 0.0)), reverse=True)
    return reranked[:]

# -----------------------
# feedback logger (simple CSV)
# -----------------------
def log_feedback(attrs: Dict[str,Any], occasion_index: str, source: str = "auto"):
    os.makedirs(MODELS_DIR, exist_ok=True)
    header = ["timestamp","source","occasion_index","body_shape","hair_type","height","skin_tone","age","raw_preds"]
    row = {
        "timestamp": int(time.time()),
        "source": source,
        "occasion_index": occasion_index,
        "body_shape": attrs.get("body_shape"),
        "hair_type": attrs.get("hair_type"),
        "height": attrs.get("height"),
        "skin_tone": attrs.get("skin_tone"),
        "age": attrs.get("age"),
        "raw_preds": json.dumps(attrs)
    }
    write_header = not safe_exists(FEEDBACK_CSV)
    try:
        with open(FEEDBACK_CSV, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=header)
            if write_header:
                w.writeheader()
            w.writerow(row)
    except Exception as e:
        st.warning(f"Couldn't write feedback: {e}")

# -----------------------
# UI
# -----------------------
generated_recs = [] # Initialize generated_recs
# st.set_page_config(page_title="Zenith Fashion — Visual Recommender", layout="wide")
st.title("Zenith Fashion — Visual Recommender + Attributes")
st.write("Choose input mode: let the model detect attributes from a person's photo, or manually enter attributes.")

# top controls
col_top = st.columns([2,1])
with col_top[1]:
    top_k = st.number_input("Top-K per attribute", min_value=1, max_value=5, value=3, step=1)
    recom_k = st.number_input("Top-K visual recommendations", min_value=2, max_value=12, value=6, step=2)
    weight_visual = st.slider("Weight: visual similarity", min_value=0.0, max_value=1.0, value=0.7, step=0.05)
    weight_attr = 1.0 - weight_visual
    strict_filter = st.checkbox("Strict attribute filter", value=False, help="Require a minimum number of attribute matches")
    strict_min_matches = st.number_input("Min attribute matches", min_value=0, max_value=5, value=1, step=1, disabled=not strict_filter)
    refresh = st.button("Reload models & index")

if refresh:
    st.cache_resource.clear()
    st.rerun()

# load embeddings & knn
with st.spinner("Loading CLIP + embeddings (first run will compute embeddings)..."):
    clip_model, clip_processor = load_clip_model()
    embs, image_files = load_or_build_embeddings()
    knn = build_knn_index(embs)

# --- Inline image generation (self-contained) ---
import os
import torch
from PIL import Image

# Cache SD pipelines so they are initialised only once per session
@st.cache_resource(show_spinner=False)
@functools.lru_cache(maxsize=2)
def _load_sd_pipeline(pipe_mode: str):
    """Return a ready-to-use Stable-Diffusion pipeline or ``None`` if unavailable.
    The result is cached across Streamlit reruns so the heavyweight model
    initialises only once. ``pipe_mode`` must be ``"img2img"`` or ``"txt2img"``.
    """
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        st.info(f"Loading Stable Diffusion {pipe_mode} pipeline on {device}...")
        
        if pipe_mode == "img2img":
            try:
                from diffusers import StableDiffusionImg2ImgPipeline
                pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
                    "stabilityai/stable-diffusion-2-base",
                    safety_checker=None,
                    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                )
            except ImportError as ie:
                st.error(f"Failed to import StableDiffusionImg2ImgPipeline: {ie}")
                st.info("Try installing diffusers: pip install diffusers transformers accelerate")
                return None
        else:
            try:
                from diffusers import StableDiffusionPipeline
                pipe = StableDiffusionPipeline.from_pretrained(
                    "stabilityai/stable-diffusion-2-base",
                    safety_checker=None,
                    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
                )
            except ImportError as ie:
                st.error(f"Failed to import StableDiffusionPipeline: {ie}")
                st.info("Try installing diffusers: pip install diffusers transformers accelerate")
                return None
                
        pipe = pipe.to(device)
        # Enable memory-saving features when on GPU
        if device == "cuda":
            pipe.enable_attention_slicing()
        st.success(f"Successfully loaded {pipe_mode} pipeline!")
        return pipe
    except Exception as e:
        st.error(f"[SD] Could not load {pipe_mode} pipeline: {e}")
        return None

# ---------------- Image generation helper ----------------

def generate_images(reference_image_path, occasion_prompt, output_folder, num_images: int = 1):
    """Generate *num_images* outfits; fall back to basic transforms if SD fails.
    The SD pipeline is loaded once and then reused, cutting generation time.
    """
    import torch
    from PIL import Image
    import os
    import traceback

    # Verify reference image exists
    if not os.path.exists(reference_image_path):
        st.error(f"Reference image not found at: {reference_image_path}")
        return []

    # Attempt Img2Img first, then Txt2Img
    st.info("Loading Stable Diffusion pipeline...")
    pipe = _load_sd_pipeline("img2img")
    pipe_mode = "img2img" if pipe is not None else None
    if pipe is None:
        st.warning("Img2Img pipeline failed to load, trying Txt2Img pipeline...")
        pipe = _load_sd_pipeline("txt2img")
        pipe_mode = "txt2img" if pipe is not None else None
        if pipe is None:
            st.error("Both Stable Diffusion pipelines failed to load. Check if diffusers package is installed.")
            st.info("Try running: pip install diffusers transformers accelerate")
            # Continue with fallback method

    # Reference image (always needed so we can still do a fallback transform)
    try:
        ref_img = Image.open(reference_image_path).convert("RGB").resize((512, 512))
        st.info(f"Successfully loaded reference image from {reference_image_path}")
    except Exception as e:
        st.error(f"Can't open reference image: {e}")
        traceback.print_exc()
        return []

    # Ensure output directory exists
    os.makedirs(output_folder, exist_ok=True)
    out_paths = []

    # Generate images
    for i in range(num_images):
        try:
            if pipe is not None and pipe_mode == "img2img":
                st.info(f"Generating image {i+1}/{num_images} using img2img mode...")
                images = pipe(
                    prompt=f"{occasion_prompt}, high quality fashion photo",
                    image=ref_img,
                    strength=0.55,
                    guidance_scale=7.0,
                    num_inference_steps=25,
                ).images
                gen = images[0]
                st.success(f"Successfully generated image {i+1} with img2img")
            elif pipe is not None and pipe_mode == "txt2img":
                st.info(f"Generating image {i+1}/{num_images} using txt2img mode...")
                images = pipe(
                    prompt=f"{occasion_prompt}, full body fashion outfit, studio photo, high resolution",
                    height=512,
                    width=512,
                    guidance_scale=7.0,
                    num_inference_steps=25,
                ).images
                gen = images[0]
                st.success(f"Successfully generated image {i+1} with txt2img")
            else:
                # Pillow fallback – mirror & light shift to make it distinct
                st.warning(f"Using fallback image generation for image {i+1} (no SD pipeline available)")
                gen = ref_img.transpose(Image.FLIP_LEFT_RIGHT if i % 2 == 0 else Image.FLIP_TOP_BOTTOM)
                gen = gen.point(lambda p: min(255, int(p * 1.05)))

            out_path = os.path.join(output_folder, f"generated_{i+1}.png")
            gen.save(out_path)
            out_paths.append(out_path)
            st.info(f"Saved generated image to {out_path}")
        except Exception as e:
            st.error(f"Generation failed in iteration {i}: {e}")
            traceback.print_exc()
            continue

    if out_paths:
        st.success(f"Successfully generated {len(out_paths)} images")
    else:
        st.error("Failed to generate any images")
    
    return out_paths

# -----------------------
# Dataset Upload Section
# -----------------------
def update_metadata_json(filename: str, predictions: Dict[str, Any], metadata_path: str = OUTFIT_META_PATH):
    """
    Update the metadata JSON file with new image predictions.
    predictions should contain: body_shape, hair_type, height, skin_tone, age, occasions, occasion_labels
    """
    try:
        # Load existing metadata
        if safe_exists(metadata_path):
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        else:
            metadata = {}
        
        # Prepare metadata entry in the expected format
        metadata_entry = {}
        
        # Convert predictions to lists (as expected by the JSON format)
        if "body_shape" in predictions and predictions["body_shape"]:
            metadata_entry["body_shape"] = predictions["body_shape"] if isinstance(predictions["body_shape"], list) else [predictions["body_shape"]]
        
        if "hair_type" in predictions and predictions["hair_type"]:
            metadata_entry["hair_type"] = predictions["hair_type"] if isinstance(predictions["hair_type"], list) else [predictions["hair_type"]]
        
        if "height" in predictions and predictions["height"]:
            metadata_entry["height"] = predictions["height"] if isinstance(predictions["height"], list) else [predictions["height"]]
        
        if "skin_tone" in predictions and predictions["skin_tone"]:
            metadata_entry["skin_tone"] = predictions["skin_tone"] if isinstance(predictions["skin_tone"], list) else [predictions["skin_tone"]]
        
        if "age" in predictions and predictions["age"]:
            metadata_entry["age"] = predictions["age"] if isinstance(predictions["age"], list) else [predictions["age"]]
        
        if "occasions" in predictions and predictions["occasions"]:
            metadata_entry["occasions"] = predictions["occasions"] if isinstance(predictions["occasions"], list) else [predictions["occasions"]]
        
        if "occasion_labels" in predictions and predictions["occasion_labels"]:
            metadata_entry["occasion_labels"] = predictions["occasion_labels"] if isinstance(predictions["occasion_labels"], list) else [predictions["occasion_labels"]]

        handled_keys = {"body_shape", "hair_type", "height", "skin_tone", "age", "occasions", "occasion_labels"}
        for extra_key, extra_value in predictions.items():
            if extra_key in handled_keys:
                continue
            if extra_value is None:
                continue
            if isinstance(extra_value, list):
                metadata_entry[extra_key] = extra_value
            else:
                metadata_entry[extra_key] = [extra_value]
        
        # Update metadata with new entry
        metadata[filename] = metadata_entry
        
        # Save updated metadata
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        return True
    except Exception as e:
        st.error(f"Failed to update metadata: {e}")
        return False

# Dataset Upload Section
if "admin_authenticated" not in st.session_state:
    st.session_state.admin_authenticated = False

with st.expander("📤 Upload Dataset Image", expanded=False):
    st.markdown("### Upload Image to Dataset")
    st.write("Upload outfit images to automatically detect attributes and add them to the dataset.")
    
    #  Multiple images uploader
    uploaded_files = st.file_uploader(
        "Choose image files",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        key="dataset_upload"
    )
    
    #  Single occasion selection for all images
    occ_keys_sorted = sorted(OCCASION_MAP.keys(), key=lambda x: int(x))
    occ_options = [(k, OCCASION_MAP[k]) for k in occ_keys_sorted]
    dataset_occ_choice = st.selectbox(
        "Select occasion (optional - will auto-detect if not selected)",
        options=[("", "Auto-detect")] + occ_options,
        format_func=lambda t: t[1],
        key="dataset_occ"
    )
    dataset_occ_index = str(dataset_occ_choice[0]) if dataset_occ_choice[0] else None

    if uploaded_files:
        if st.button("Process and Add to Dataset", key="process_dataset"):
            with st.spinner("Processing images and detecting attributes..."):
                for dataset_upload in uploaded_files:
                    try:
                        # Read image data
                        image_bytes = dataset_upload.read()
                        dataset_img = Image.open(BytesIO(image_bytes)).convert("RGB")
                        st.image(dataset_img, caption=f"Uploaded: {dataset_upload.name}", width=360)
                        
                        # Run all attribute predictions
                        pred_results = {}

                        # Body shape
                        if body_shape_torch_model is not None:
                            try:
                                body_shape_preds = predict_torch(body_shape_torch_model, dataset_img, "body_shape", top_k=1)
                                if body_shape_preds:
                                    pred_results["body_shape"] = [body_shape_preds[0]["label"]]
                            except Exception as e:
                                st.warning(f"Body shape prediction failed: {e}")

                        # Hair type
                        if "hair_type" in keras_models:
                            try:
                                hair_type_preds = predict_keras(keras_models["hair_type"], dataset_img, "hair_type", target_size=(224, 224), top_k=1)
                                if hair_type_preds:
                                    pred_results["hair_type"] = [hair_type_preds[0]["label"]]
                            except Exception as e:
                                st.warning(f"Hair type prediction failed: {e}")

                        # Height
                        if "height" in keras_models:
                            try:
                                height_preds = predict_keras(keras_models["height"], dataset_img, "height", target_size=(224, 224), top_k=1)
                                if height_preds:
                                    pred_results["height"] = [height_preds[0]["label"]]
                            except Exception as e:
                                st.warning(f"Height prediction failed: {e}")

                        # Skin tone
                        if "skin_tone" in keras_models:
                            try:
                                skin_tone_preds = predict_keras(keras_models["skin_tone"], dataset_img, "skin_tone", target_size=(128, 128), top_k=1)
                                if skin_tone_preds:
                                    pred_results["skin_tone"] = [skin_tone_preds[0]["label"]]
                            except Exception as e:
                                st.warning(f"Skin tone prediction failed: {e}")

                        # Age
                        # if "age" in keras_models:
                        #     try:
                        #         age_preds = predict_keras(keras_models["age"], dataset_img, "age", target_size=(128, 128), top_k=1)
                        #         if age_preds:
                        #             pred_results["age"] = [age_preds[0]["label"]]
                        #     except Exception as e:
                        # #         st.warning(f"Age prediction failed: {e}")
                        # # Age - DeepFace
                        # try:
                        #     import tempfile, os
                        #     from deepface import DeepFace
                        #     with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                        #         dataset_img.save(tmp.name)
                        #         tmp_path = tmp.name
                        #     age_result = DeepFace.analyze(tmp_path, actions=['age'], detector_backend='opencv', enforce_detection=False)
                        #     predicted_age = age_result[0]['age']
                        #     if predicted_age < 18: age_label = 'teen'
                        #     elif predicted_age < 25: age_label = 'young_adult'
                        #     elif predicted_age < 35: age_label = 'adult'
                        #     elif predicted_age < 50: age_label = 'middle_aged'
                        #     else: age_label = 'senior'
                        #     os.unlink(tmp_path)
                        # except Exception as e:
                        #     st.warning(f"Age prediction failed: {e}")
                        

                        # Occasion
                        if dataset_occ_index:
                            pred_results["occasions"] = [dataset_occ_index]
                            pred_results["occasion_labels"] = [OCCASION_MAP.get(dataset_occ_index, "Unknown")]
                        elif occasion_model is not None:
                            try:
                                occasion_preds = predict_torch(occasion_model, dataset_img, "occasion", top_k=1)
                                if occasion_preds:
                                    occ_idx = str(occasion_preds[0]["index"])
                                    pred_results["occasions"] = [occ_idx]
                                    pred_results["occasion_labels"] = [OCCASION_MAP.get(occ_idx, "Unknown")]
                            except Exception as e:
                                st.warning(f"Occasion prediction failed: {e}")

                        # Display predictions
                        st.markdown("#### Detected Attributes")
                        pred_cols = st.columns(3)
                        with pred_cols[0]:
                            if "body_shape" in pred_results:
                                st.write(f"**Body Shape:** {', '.join(pred_results['body_shape'])}")
                            if "height" in pred_results:
                                st.write(f"**Height:** {', '.join(pred_results['height'])}")
                        with pred_cols[1]:
                            if "hair_type" in pred_results:
                                st.write(f"**Hair Type:** {', '.join(pred_results['hair_type'])}")
                            if "skin_tone" in pred_results:
                                st.write(f"**Skin Tone:** {', '.join(pred_results['skin_tone'])}")
                        with pred_cols[2]:
                            if "occasions" in pred_results:
                                st.write(f"**Occasion:** {', '.join(pred_results.get('occasion_labels', []))}")
                            if "age" in pred_results:
                                st.write(f"**Age:** {', '.join(pred_results['age'])}")

                        # Generate unique filename
                        import time
                        timestamp = int(time.time())
                        original_name = dataset_upload.name
                        file_ext = os.path.splitext(original_name)[1] or ".jpg"
                        new_filename = f"uploaded_{timestamp}_{original_name}" if original_name else f"uploaded_{timestamp}{file_ext}"

                        # Save image to extracted_images directory
                        os.makedirs(OUTFIT_IMAGES_DIR, exist_ok=True)
                        image_save_path = os.path.join(OUTFIT_IMAGES_DIR, new_filename)
                        dataset_img.save(image_save_path)

                        # Update metadata JSON
                        if update_metadata_json(new_filename, pred_results):
                            st.success(f"✅ Image saved as '{new_filename}' and metadata updated!")
                            st.info("💡 **Note:** You may need to click 'Reload models & index' to see this image in recommendations.")

                            # Clear cache to force reload of embeddings on next run
                            st.cache_resource.clear()
                        else:
                            st.error("Failed to update metadata file.")

                    except Exception as e:
                        st.error(f"Error processing image: {e}")
                        import traceback
                        st.code(traceback.format_exc())

# -----------------------
# Admin manual upload section
# -----------------------
with st.expander("🔐 Admin: Manual Dataset Entry", expanded=False):
    if not ADMIN_PASSWORD:
        st.info("Admin password not configured. Set the 'ZENITH_ADMIN_PASSWORD' environment variable to enable this feature.")
    else:
        if not st.session_state.admin_authenticated:
            admin_pwd = st.text_input("Enter admin password", type="password", key="admin_password")
            if st.button("Unlock Admin Tools", key="admin_unlock"):
                if admin_pwd == ADMIN_PASSWORD:
                    st.session_state.admin_authenticated = True
                    st.success("Admin mode enabled for this session.")
                else:
                    st.error("Incorrect password. Please try again.")
        else:
            st.success("Admin mode is active.")
            if st.button("Lock Admin Tools", key="admin_lock"):
                st.session_state.admin_authenticated = False
                st.info("Admin mode disabled.")
            else:
                body_shape_choices = sorted(set(labels_map.get("body_shape", {}).values())) if labels_map else []
                hair_type_choices = sorted(set(labels_map.get("hair_type", {}).values())) if labels_map else []
                height_choices = sorted(set(labels_map.get("height", {}).values())) if labels_map else []
                skin_tone_choices = sorted(set(labels_map.get("skin_tone", {}).values())) if labels_map else []
                age_choices = sorted(set(labels_map.get("age", {}).values())) if labels_map else []
                occasion_label_choices = list(OCCASION_MAP.values())

                with st.form("admin_manual_upload_form", clear_on_submit=False):
                    admin_upload = st.file_uploader("Upload outfit image", type=["jpg", "jpeg", "png"], key="admin_dataset_upload")
                    admin_filename_input = st.text_input("Custom filename (optional, include extension)", value="", key="admin_filename")

                    col_admin_left, col_admin_right = st.columns(2)
                    with col_admin_left:
                        admin_body_shape = st.multiselect("Body shape tags", options=body_shape_choices, key="admin_body_shape_tags")
                        admin_hair_type = st.multiselect("Hair type tags", options=hair_type_choices, key="admin_hair_type_tags")
                        admin_height = st.multiselect("Height tags", options=height_choices, key="admin_height_tags")
                    with col_admin_right:
                        admin_skin_tone = st.multiselect("Skin tone tags", options=skin_tone_choices, key="admin_skin_tone_tags")
                        admin_age = st.multiselect("Age tags", options=age_choices, key="admin_age_tags")
                        admin_occasion_labels = st.multiselect("Occasion labels", options=occasion_label_choices, key="admin_occasion_labels")

                    admin_extra = st.text_area(
                        "Additional metadata (optional)",
                        help="Enter key:value pairs, one per line. Separate multiple values with commas. Example: trend:Boho,Minimal",
                        key="admin_additional_metadata"
                    )

                    submit_admin = st.form_submit_button("Upload and Update Metadata")

                if submit_admin:
                    if admin_upload is None:
                        st.error("Please upload an image to continue.")
                    else:
                        try:
                            image_bytes = admin_upload.getvalue()
                            admin_img = Image.open(BytesIO(image_bytes)).convert("RGB")
                            st.image(admin_img, caption="Uploaded image preview", width=360)

                            original_name = admin_filename_input.strip() or os.path.basename(admin_upload.name or "")
                            base_name = original_name.replace(" ", "_")
                            if not base_name:
                                timestamp = int(time.time())
                                file_ext = os.path.splitext(admin_upload.name or "")[1] or ".jpg"
                                base_name = f"admin_{timestamp}{file_ext}"
                            if not os.path.splitext(base_name)[1]:
                                original_ext = os.path.splitext(admin_upload.name or "")[1] or ".jpg"
                                base_name = f"{base_name}{original_ext}"
                            base_name = os.path.basename(base_name)

                            os.makedirs(OUTFIT_IMAGES_DIR, exist_ok=True)
                            image_save_path = os.path.join(OUTFIT_IMAGES_DIR, base_name)
                            admin_img.save(image_save_path)

                            admin_metadata = {}
                            if admin_body_shape:
                                admin_metadata["body_shape"] = admin_body_shape
                            if admin_hair_type:
                                admin_metadata["hair_type"] = admin_hair_type
                            if admin_height:
                                admin_metadata["height"] = admin_height
                            if admin_skin_tone:
                                admin_metadata["skin_tone"] = admin_skin_tone
                            if admin_age:
                                admin_metadata["age"] = admin_age
                            if admin_occasion_labels:
                                occ_indices = []
                                for label in admin_occasion_labels:
                                    for idx, occ_label in OCCASION_MAP.items():
                                        if occ_label == label:
                                            occ_indices.append(str(idx))
                                            break
                                if occ_indices:
                                    admin_metadata["occasions"] = occ_indices
                                admin_metadata["occasion_labels"] = admin_occasion_labels

                            if admin_extra:
                                for line in admin_extra.splitlines():
                                    if ":" not in line:
                                        continue
                                    key, raw_values = line.split(":", 1)
                                    key = key.strip()
                                    if not key:
                                        continue
                                    values = [value.strip() for value in raw_values.split(",") if value.strip()]
                                    if values:
                                        admin_metadata[key] = values

                            if update_metadata_json(base_name, admin_metadata):
                                st.success(f"✅ Image '{base_name}' saved and metadata updated.")
                                st.info("Reload embeddings via 'Reload models & index' to include this image in recommendations.")
                                st.cache_resource.clear()
                            else:
                                st.error("Failed to update metadata file.")
                        except Exception as admin_err:
                            st.error(f"Error processing admin upload: {admin_err}")
                            import traceback
                            st.code(traceback.format_exc())

# Input mode
input_mode = st.radio("Input mode", options=["Auto — upload person photo", "Manual — enter attributes"], index=0)
if "manual_ready_to_upload" not in st.session_state:
    st.session_state.manual_ready_to_upload = False

def options_for(key, fallback):
    if labels_map and key in labels_map:
        values = [labels_map[key][k] for k in sorted(labels_map[key].keys(), key=lambda x:int(x))]
        return values
    return fallback

body_shape_opts = options_for("body_shape", ["rectangular","pear","hourglass","apple","inverted_triangle"])
hair_type_opts = options_for("hair_type", ["straight","wavy","curly","coily","bald"])
height_opts = options_for("height", ["short","average","tall"])
skin_tone_opts = options_for("skin_tone", ["very_light","light","medium","tan","deep"])
occasion_opts = [OCCASION_MAP[k] for k in sorted(OCCASION_MAP.keys(), key=lambda x:int(x))]
age_opts = ["teen","young_adult","adult","middle_aged","senior"]

# -----------------------
# AUTO flow: upload -> choose occasion -> Predict button triggers predictions & recommendations
# -----------------------
if input_mode.startswith("Auto"):
    uploaded = st.file_uploader("Upload person's photo (front-facing recommended)", type=["jpg","jpeg","png"])
    if uploaded:
        try:
            img = Image.open(BytesIO(uploaded.read())).convert("RGB")
        except Exception as e:
            st.error(f"Can't open image: {e}")
            st.stop()
        st.image(img, caption="Input image", width=360)

        # choose occasion first
        st.markdown("### Pick a target occasion for outfit recommendations (this filters results)")
        occ_keys_sorted = sorted(OCCASION_MAP.keys(), key=lambda x:int(x))
        occ_options = [(k, OCCASION_MAP[k]) for k in occ_keys_sorted]
        occ_choice = st.selectbox("Select occasion", options=occ_options, format_func=lambda t: t[1])
        occ_index = str(occ_choice[0])

        # Predict button — nothing runs until clicked
        if st.button("Predict"):
            st.write("Running attribute predictors — one moment.")
            results = {}
            if body_shape_torch_model is not None:
                try:
                    results["body_shape"] = predict_torch(body_shape_torch_model, img, "body_shape", top_k=top_k)
                except Exception as e:
                    results["body_shape"] = [{"label": "error", "score": str(e)}]
            else:
                results["body_shape"] = [{"label": "model_unavailable", "score": 0}]

            if "hair_type" in keras_models:
                try:
                    results["hair_type"] = predict_keras(keras_models["hair_type"], img, "hair_type", target_size=(224,224), top_k=top_k)
                except Exception as e:
                    results["hair_type"] = [{"label":"error","score":str(e)}]
            if "height" in keras_models:
                try:
                    results["height"] = predict_keras(keras_models["height"], img, "height", target_size=(224,224), top_k=top_k)
                except Exception as e:
                    results["height"] = [{"label":"error","score":str(e)}]
            if "skin_tone" in keras_models:
                try:
                    results["skin_tone"] = predict_keras(keras_models["skin_tone"], img, "skin_tone", target_size=(128,128), top_k=top_k)
                except Exception as e:
                    results["skin_tone"] = [{"label":"error","score":str(e)}]
            # try:
            #     import tempfile, os
            #     from deepface import DeepFace
            #     with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            #         img.save(tmp.name)
            #         tmp_path = tmp.name
            #     age_result = DeepFace.analyze(tmp_path, actions=['age'], detector_backend='opencv', enforce_detection=False)
            #     predicted_age = age_result[0]['age']
            #     if predicted_age < 18: age_label = 'teen'
            #     elif predicted_age < 25: age_label = 'young_adult'
            #     elif predicted_age < 35: age_label = 'adult'
            #     elif predicted_age < 50: age_label = 'middle_aged'
            #     else: age_label = 'senior'
            #     results["age"] = [{"label": age_label, "score": predicted_age}]
            #     os.unlink(tmp_path)
            # except Exception as e:
            #     results["age"] = [{"label":"error","score":str(e)}]
                if occasion_model is not None:
                  try:
                      results["occasion_model"] = predict_torch(occasion_model, img, "occasion", top_k=top_k)
                  except Exception as e:
                      results["occasion_model"] = [{"label":"error","score":str(e)}]

            # show predictions
            st.markdown("## Predictions")
            pc = st.columns(3)
            left, mid, right = pc
            with left:
                if "body_shape" in results:
                    st.markdown("*Body shape*")
                    st.table(results["body_shape"])
                if "height" in results:
                    st.markdown("*Height*")
                    st.table(results["height"])
            with mid:
                if "hair_type" in results:
                    st.markdown("*Hair type*")
                    st.table(results["hair_type"])
                if "skin_tone" in results:
                    st.markdown("*Skin tone*")
                    st.table(results["skin_tone"])
            with right:
                if "occasion_model" in results:
                    st.markdown("*Occasion (model)*")
                    st.table(results["occasion_model"])
                if "age" in results:
                    st.markdown("*Age (top)*")
                    st.table(results["age"])

            # log feedback for later training (we store top label names if possible)
            feedback_attrs = {
                "body_shape": results.get("body_shape",[{}])[0].get("label"),
                "hair_type": results.get("hair_type",[{}])[0].get("label"),
                "height": results.get("height",[{}])[0].get("label"),
                "skin_tone": results.get("skin_tone",[{}])[0].get("label"),
                "age": results.get("age",[{}])[0].get("label"),
                "raw_results": results
            }
            log_feedback(feedback_attrs, occ_index, source="auto")
            st.session_state['feedback_attrs'] = feedback_attrs

            # visual recommendations (filter by occasion if possible)
            st.markdown("## Visual Recommendations (filtered by your selected occasion)")

            # Ensure session keys
            if 'generated_recs' not in st.session_state:
                st.session_state.generated_recs = []
            # If we already generated in this session, use them, else fetch
            if st.session_state.generated_recs:
                generated_recs = st.session_state.generated_recs
            else:
                generated_recs = retrieve_generated_outfits(img, top_k=recom_k, occasion_filter=occ_index)
                st.session_state.generated_recs = generated_recs
            
            # If no AI-generated outfits available, note it for now (button comes later)
            if not generated_recs:
                st.info("No AI-generated outfits yet. Scroll down to generate one after viewing dataset recommendations.")
            
            if generated_recs:
                st.subheader("AI-Generated Outfit Recommendations")
                cols = st.columns(min(3, len(generated_recs)))
                for i, match in enumerate(generated_recs[:min(len(cols), len(generated_recs))]):
                    with cols[i]:
                        st.write(f"Match score: {match['score']:.2f}")
                        st.write(f"Occasion: {match['occasion']}")
                        if match.get('file_path') and os.path.exists(match['file_path']):
                            img = safe_open_image(match['file_path'])
                            if img:
                                st.image(img, use_column_width=True)
                            else:
                                st.error(f"Could not load image: {match['file_path']}")

            # Initialize recs variable
            recs = []
            
            # Always get dataset recommendations first, regardless of whether we have AI-generated outfits
            if knn is None or embs.shape[0]==0:
                st.warning("No extracted images found or embeddings missing. Put images into extracted_images and restart app.")
            else:
                # try with a slightly lower similarity threshold to be more permissive
                recs = recommend_by_image(img, embs, image_files, knn, clip_model, clip_processor, topk=max(recom_k, 6), min_sim=0.08, occasion_filter=occ_index, meta=extracted_meta)
                # re-rank by attributes if any results
                if recs:
                    target_attrs_for_rerank = {
                        "body_shape": feedback_attrs.get("body_shape"),
                        "hair_type": feedback_attrs.get("hair_type"),
                        "height": feedback_attrs.get("height"),
                        "skin_tone": feedback_attrs.get("skin_tone"),
                        "age": feedback_attrs.get("age"),
                    }
                    recs = rerank_by_attributes(recs, extracted_meta, target_attrs_for_rerank, weight_visual=weight_visual, weight_attr=weight_attr, strict_min_matches=(strict_min_matches if strict_filter else 0))
                
                # Debug output to see what's happening
                st.write(f"Found {len(recs)} recommendations from dataset")
                
                # Display the dataset recommendations first
                if recs:
                    st.markdown("### Dataset Recommendations")
                    cols = st.columns(2)
                    for i, r in enumerate(recs):
                        c = cols[i % 2]
                        c.markdown(f"{r['file']}")
                        try:
                            c.image(Image.open(r["path"]), width=360)
                        except Exception:
                            c.write("Image exists but couldn't open")
                        sim_txt = f"sim={r.get('score', 0):.3f}" if r.get('score') is not None else ""
                        attr_txt = f", attr={r.get('attr_matches',0)}/{r.get('attr_total',0)}" if r.get('attr_total',0) else ""
                        final_txt = f", final={r.get('final_score',0):.3f}" if r.get('final_score') is not None else ""
                        c.caption(f"{sim_txt}{attr_txt}{final_txt}")
                
                # If still no recommendations, try without occasion filter as a last resort
                if not recs and occ_index is not None:
                    st.warning("No matches found with occasion filter. Trying without filter...")
                    recs = recommend_by_image(img, embs, image_files, knn, clip_model, clip_processor, topk=max(recom_k, 6), min_sim=0.08, occasion_filter=None, meta=extracted_meta)
                    
                    # Display unfiltered recommendations if found
                    if recs:
                        st.markdown("### Unfiltered Recommendations")
                        cols = st.columns(2)
                        for i, r in enumerate(recs):
                            c = cols[i % 2]
                            c.markdown(f"{r['file']}")
                            try:
                                c.image(Image.open(r["path"]), width=360)
                            except Exception:
                                c.write("Image exists but couldn't open")
                            sim_txt = f"sim={r.get('score', 0):.3f}" if r.get('score') is not None else ""
                            c.caption(f"{sim_txt}")
            
            # Now display AI-generated recommendations if available
            if generated_recs:
                # Display AI-generated recommendations after dataset recommendations
                st.markdown("### AI-Generated Recommendations")


                if not recs:
                    # diagnostic: count how many images carry the selected occasion in metadata
                    try:
                        occ_tagged_count = 0
                        for fn, meta in extracted_meta.items():
                            occs = meta.get("occasions", set())
                            if str(occ_index) in occs:
                                occ_tagged_count += 1
                        st.info(f"No visually similar outfits found for this occasion. Tagged images for this occasion: {occ_tagged_count}.")
                    except Exception:
                        pass

                    # pure-occasion fallback: show images tagged with this occasion (no similarity)
                    if extracted_meta:
                        occ_only = []
                        for fn, meta in extracted_meta.items():
                            occs = meta.get("occasions", set())
                            if str(occ_index) in occs:
                                occ_only.append({"file": fn, "score": 0.0, "path": os.path.join(OUTFIT_IMAGES_DIR, fn)})

        # AI outfit generation section - outside of Predict button block
        if uploaded and not st.session_state.get('generated_recs', []):
            generate_clicked = st.button("Generate AI outfit")
            if generate_clicked:
                st.info("Generating a new AI outfit – please wait...")
                with st.spinner("Running diffusion model..."):
                    reference_image_path = "temp_uploaded_image.jpg"
                    img.save(reference_image_path)

                    occasion_prompt = OCCASION_MAP.get(int(occ_index), "stylish outfit") if occ_index else "stylish outfit"
                    output_folder = os.path.join(MODELS_DIR, "generated_images")
                    os.makedirs(output_folder, exist_ok=True)
                    generated_image_paths = generate_images(reference_image_path, occasion_prompt, output_folder)
                    vectors = []
                    for image_path in generated_image_paths:
                        try:
                            vec = extract_embedding_from_image(Image.open(image_path))
                            if vec is not None and len(vec) > 0:
                                vectors.append({
                                    "id": os.path.basename(image_path),
                                    "values": vec,
                                    "metadata": {
                                        "source": "generated",
                                        "file_path": image_path,
                                        "occasion": occasion_prompt,
                                        "reference_image": reference_image_path
                                    }
                                })
                        except Exception as e:
                            print(f"Failed to index generated image {image_path}: {e}")
                    if vectors:
                        index.upsert(vectors=vectors)
                        st.success(f"Generated and indexed {len(vectors)} new AI outfits!")
                        generated_recs = retrieve_generated_outfits(img, top_k=recom_k, occasion_filter=occ_index)
                        # Fallback: if retrieval fails, use the just-generated images directly
                        if not generated_recs:
                            generated_recs = [
                                {
                                    "score": 1.0,
                                    "occasion": occasion_prompt,
                                    "file_path": p,
                                }
                                for p in generated_image_paths
                            ]
                        st.session_state.generated_recs = generated_recs  # persist in session
                        # Directly show the newly generated outfits without rerunning
                        if generated_recs:
                            st.markdown("### AI-Generated Outfit Recommendations")
                            cols = st.columns(min(3, len(generated_recs)))
                            for i, match in enumerate(generated_recs[:min(len(cols), len(generated_recs))]):
                                with cols[i]:
                                    st.write(f"Match score: {match.get('score',1):.2f}")
                                    st.write(f"Occasion: {OCCASION_MAP.get(str(match.get('occasion')), match.get('occasion','N/A'))}")
                                    if match.get('file_path') and os.path.exists(match['file_path']):
                                        gimg = safe_open_image(match['file_path'])
                                        if gimg:
                                            st.image(gimg, width=360)
                                        else:
                                            st.error(f"Could not load image: {match['file_path']}")
                    else:
                        st.error("Failed to generate or index new outfits.")
                        if occ_only:
                            st.markdown("### Occasion-matched outfits (no visual similarity criteria)")
                            occ_only = occ_only[:recom_k]
                            cols = st.columns(2)
                            for i, r in enumerate(occ_only):
                                c = cols[i % 2]
                                c.markdown(f"{r['file']}")
                                try:
                                    c.image(Image.open(r["path"]), width=360)
                                except Exception:
                                    c.write("Image exists but couldn't open")
                                c.caption("occasion match")

                    # fallback to attributes-based (if metadata exists) or unfiltered cluster
                    manual_sim_attrs = {
                        "body_shape": feedback_attrs.get("body_shape") if 'feedback_attrs' in locals() else st.session_state.get('feedback_attrs',{}).get('body_shape'),
                        "hair_type": feedback_attrs.get("hair_type") if 'feedback_attrs' in locals() else st.session_state.get('feedback_attrs',{}).get('hair_type'),
                        "height": feedback_attrs.get("height") if 'feedback_attrs' in locals() else st.session_state.get('feedback_attrs',{}).get('height'),
                        "skin_tone": feedback_attrs.get("skin_tone") if 'feedback_attrs' in locals() else st.session_state.get('feedback_attrs',{}).get('skin_tone'),
                        "age": feedback_attrs.get("age") if 'feedback_attrs' in locals() else st.session_state.get('feedback_attrs',{}).get('age')
                    }
                    recs = recommend_by_attributes(manual_sim_attrs, embs, image_files, topk=recom_k, occasion_filter=occ_index, meta=extracted_meta)
                    for rec in recs:
                        rec_file = rec["file"]
                        score = rec.get("score", None)
                        path = os.path.join(OUTFIT_IMAGES_DIR, rec_file)
                        img_local = safe_open_image(path)
                        if img_local is not None:
                            caption = f"{rec_file} (score={score:.4f})" if score is not None else rec_file
                            st.image(img_local, caption=caption)
                        else:
                            if score is not None:
                                st.write(f"{rec_file} - couldn't display, score={score:.4f}")
                            else:
                                st.write(f"{rec_file} - couldn't display")

                    if not recs:
                        # Regardless of metadata presence, show unfiltered visual recommendations as a last resort
                        st.warning("Showing unfiltered visual recommendations (no matches for the selected occasion).")
                        recs = recommend_by_image(img, embs, image_files, knn, clip_model, clip_processor, topk=recom_k, min_sim=0.08, occasion_filter=None, meta=None)
                if recs:
                    # two-column layout with smaller images
                    cols = st.columns(2)
                    for i, r in enumerate(recs):
                        c = cols[i % 2]
                        c.markdown(f"{r['file']}")
                        try:
                            c.image(Image.open(r["path"]), width=360)
                        except Exception:
                            c.write("Image exists but couldn't open")
                        sim_txt = f"sim={r.get('score', 0):.3f}" if r.get('score') is not None else ""
                        attr_txt = f", attr={r.get('attr_matches',0)}/{r.get('attr_total',0)}" if r.get('attr_total',0) else ""
                        final_txt = f", final={r.get('final_score',0):.3f}" if r.get('final_score') is not None else ""
                        c.caption(f"{sim_txt}{attr_txt}{final_txt}")
                else:
                    st.write("No visually similar images found. Consider adding more images to the extracted_images folder or adding metadata.")

    else:
        st.info("Upload an image to get visual recommendations and predicted attributes.")

# -----------------------
# MANUAL flow: can predict without reference image using metadata
# -----------------------
else:
    st.markdown("### Manual attributes (enter yours if you prefer not to upload a face photo)")
    c1, c2 = st.columns(2)
    with c1:
        body_shape = st.selectbox("Body shape", options=body_shape_opts, index=0)
        hair_type = st.selectbox("Hair type", options=hair_type_opts, index=0)
        height = st.selectbox("Height", options=height_opts, index=0)
    with c2:
        skin_tone = st.selectbox("Skin tone", options=skin_tone_opts, index=2)
        occasion_label = st.selectbox("Occasion (target)", options=occasion_opts, index=0)
        age_manual = st.selectbox("Age group (approx.)", options=age_opts, index=2)

    manual_inputs = {
        "body_shape": body_shape,
        "hair_type": hair_type,
        "height": height,
        "skin_tone": skin_tone,
        "occasion_label": occasion_label,
        "age": age_manual,
    }

    st.markdown("You can either:\n- Use these manual attributes only and click *Predict (manual)* to get outfit suggestions from metadata, or\n- Click *Now upload reference image* to provide a photo to get visual recommendations based on an image.\n- Or, preview an *Example outfit* from the extracted dataset and see what the models predict for it.")

    # --- Example outfit preview ---
    if st.button("Show example outfit (random from dataset)"):
        dataset_files = list_image_files(OUTFIT_IMAGES_DIR)
        if not dataset_files:
            st.warning("No images found in extracted_images folder.")
        else:
            ex_path = random.choice(dataset_files)
            try:
                ex_img = Image.open(ex_path).convert("RGB")
                st.image(ex_img, caption=f"Example outfit: {os.path.basename(ex_path)}", width=360)
            except Exception as e:
                st.error(f"Failed to open example image: {e}")
                ex_img = None

            if ex_img is not None:
                st.write("Running attribute predictors on example — one moment.")
                ex_results = {}
                if body_shape_torch_model is not None:
                    try:
                        ex_results["body_shape"] = predict_torch(body_shape_torch_model, ex_img, "body_shape", top_k=top_k)
                    except Exception as e:
                        ex_results["body_shape"] = [{"label":"error","score":str(e)}]
                else:
                    ex_results["body_shape"] = [{"label":"model_unavailable","score":0}]

                if "hair_type" in keras_models:
                    try:
                        ex_results["hair_type"] = predict_keras(keras_models["hair_type"], ex_img, "hair_type", target_size=(224,224), top_k=top_k)
                    except Exception as e:
                        ex_results["hair_type"] = [{"label":"error","score":str(e)}]
                if "height" in keras_models:
                    try:
                        ex_results["height"] = predict_keras(keras_models["height"], ex_img, "height", target_size=(224,224), top_k=top_k)
                    except Exception as e:
                        ex_results["height"] = [{"label":"error","score":str(e)}]
                if "skin_tone" in keras_models:
                    try:
                        ex_results["skin_tone"] = predict_keras(keras_models["skin_tone"], ex_img, "skin_tone", target_size=(128,128), top_k=top_k)
                    except Exception as e:
                        ex_results["skin_tone"] = [{"label":"error","score":str(e)}]
                try:
                    import tempfile, os
                    from deepface import DeepFace
                    with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
                        ex_img.save(tmp.name)
                        tmp_path = tmp.name
                    age_result = DeepFace.analyze(tmp_path, actions=['age'], detector_backend='mtcnn', enforce_detection=False)
                    predicted_age = age_result[0]['age']
                    if predicted_age < 20: age_label = 'teen'
                    elif predicted_age < 30: age_label = 'young_adult'
                    elif predicted_age < 45: age_label = 'adult'
                    elif predicted_age < 60: age_label = 'middle_aged'
                    else: age_label = 'senior'
                    ex_results["age"] = [{"label": age_label, "score": predicted_age}]
                    os.unlink(tmp_path)
                except Exception as e:
                    ex_results["age"] = [{"label":"error","score":str(e)}]
                if occasion_model is not None:
                    try:
                        ex_results["occasion_model"] = predict_torch(occasion_model, ex_img, "occasion", top_k=top_k)
                    except Exception as e:
                        ex_results["occasion_model"] = [{"label":"error","score":str(e)}]

                st.markdown("### Example Predictions")
                pc2 = st.columns(3)
                l2, m2, r2 = pc2
                with l2:
                    if "body_shape" in ex_results:
                        l2.markdown("*Body shape*")
                        l2.table(ex_results["body_shape"])
                    if "height" in ex_results:
                        l2.markdown("*Height*")
                        l2.table(ex_results["height"])
                with m2:
                    if "hair_type" in ex_results:
                        m2.markdown("*Hair type*")
                        m2.table(ex_results["hair_type"])
                    if "skin_tone" in ex_results:
                        m2.markdown("*Skin tone*")
                        m2.table(ex_results["skin_tone"])
                with r2:
                    if "occasion_model" in ex_results:
                        r2.markdown("*Occasion (model)*")
                        r2.table(ex_results["occasion_model"])
                    if "age" in ex_results:
                        r2.markdown("*Age (top)*")
                        r2.table(ex_results["age"])


    col_manual = st.columns([1,1,1])
    with col_manual[0]:
        if st.button("Show manual attributes"):
            st.session_state.manual_ready_to_upload = False
    with col_manual[1]:
        if st.button("Now upload reference image →"):
            st.session_state.manual_ready_to_upload = True
    with col_manual[2]:
        if st.button("Reset manual inputs"):
            st.session_state.manual_ready_to_upload = False
            st.rerun()

    # display manual attributes
    st.markdown("## Manual Predictions")
    pc = st.columns(3)
    left, mid, right = pc
    with left:
        st.markdown("*Body shape*"); st.table([{"label": body_shape}])
        st.markdown("*Height*"); st.table([{"label": height}])
    with mid:
        st.markdown("*Hair type*"); st.table([{"label": hair_type}])
        st.markdown("*Skin tone*"); st.table([{"label": skin_tone}])
    with right:
        st.markdown("*Occasion (manual)*"); st.table([{"label": occasion_label}])
        st.markdown("*Age (approx.)*"); st.table([{"label": age_manual}])

    # Predict using only manual attributes (no reference image)
    if st.button("Predict (manual)"):
        # map manual occasion label back to index
        manual_occ_key = None
        for k, label in OCCASION_MAP.items():
            if label == occasion_label:
                manual_occ_key = str(k)
                break

        st.write("Finding matching outfits from metadata...")
        attrs_for_search = {
            "body_shape": body_shape,
            "hair_type": hair_type,
            "height": height,
            "skin_tone": skin_tone,
            "age": age_manual
        }
        recs = recommend_by_attributes(attrs_for_search, embs, image_files, topk=recom_k, occasion_filter=manual_occ_key, meta=extracted_meta)
        if not recs:
            # fallback: occasion only
            if extracted_meta:
                st.info("No direct attribute matches found in metadata. Trying occasion-based suggestions.")
                recs = []
                for fn, meta in extracted_meta.items():
                    occs = meta.get("occasions", set())
                    if manual_occ_key and str(manual_occ_key) in occs:
                        recs.append({"file": fn, "score": 0.0, "path": os.path.join(OUTFIT_IMAGES_DIR, fn)})
                recs = recs[:recom_k]
            else:
                # last resort: show top images (first N or random sample)
                files = image_files
                if files:
                    sample_files = files[:recom_k] if len(files) >= recom_k else files
                    recs = [{"file": os.path.basename(f), "score": 0.0, "path": f} for f in sample_files]
                else:
                    recs = []

        # log manual feedback for later training
        log_feedback(attrs_for_search, manual_occ_key or "", source="manual")

        st.markdown("## Manual-based Recommendations")
        if recs:
            cols = st.columns(min(3, len(recs)))
            for i, r in enumerate(recs):
                c = cols[i % len(cols)]
                c.markdown(f"{r['file']}")
                try:
                    c.image(Image.open(r["path"]))
                except Exception:
                    c.write("Image exists but couldn't open")
                c.caption(f"match_score={r['score']}")
        else:
            st.write("No recommendations available — add metadata for extracted images or add more images.")

    # optionally allow upload of reference image for visual recommendations
    if st.session_state.manual_ready_to_upload:
        st.markdown("### Upload reference image for visual recommendations (optional)")
        ref_uploaded = st.file_uploader("Upload reference image (this will be used as query for CLIP-based visual recommendations)", type=["jpg","jpeg","png"], key="manual_ref")
        if ref_uploaded:
            try:
                ref_img = Image.open(BytesIO(ref_uploaded.read())).convert("RGB")
            except Exception as e:
                st.error(f"Can't open image: {e}")
                st.stop()
            st.image(ref_img, caption="Reference image", width=360)

            # find manual occ index
            manual_occ_key = None
            for k, label in OCCASION_MAP.items():
                if label == occasion_label:
                    manual_occ_key = str(k)
                    break

            if knn is None or embs.shape[0]==0:
                st.warning("No extracted images found or embeddings missing. Put images into extracted_images and restart app.")
            else:
                recs = recommend_by_image(ref_img, embs, image_files, knn, clip_model, clip_processor, topk=max(recom_k, 6), min_sim=0.08, occasion_filter=manual_occ_key, meta=extracted_meta)
                # Re-rank by selected manual attributes
                manual_attrs_for_rerank = {
                    "body_shape": body_shape,
                    "hair_type": hair_type,
                    "height": height,
                    "skin_tone": skin_tone,
                    "age": age_manual,
                }
                recs = rerank_by_attributes(recs, extracted_meta, manual_attrs_for_rerank, weight_visual=weight_visual, weight_attr=weight_attr, strict_min_matches=(strict_min_matches if strict_filter else 0))
                if not recs:
                    if not extracted_meta:
                        st.warning("No image→occasion metadata found. Showing unfiltered visual recommendations instead.")
                        recs = recommend_by_image(ref_img, embs, image_files, knn, clip_model, clip_processor, topk=max(recom_k, 6), min_sim=0.08, occasion_filter=None, meta=None)
                    else:
                        st.info("No visually similar outfits found for the selected occasion. Try a different occasion or lower similarity threshold.")
                st.markdown("## Visual Recommendations (from extracted images)")
                if recs:
                    cols = st.columns(2)
                    for i, r in enumerate(recs):
                        c = cols[i % 2]
                        c.markdown(f"{r['file']}")
                        try:
                            c.image(Image.open(r["path"]), width=360)
                        except Exception:
                            c.write("Image exists but couldn't open")
                        sim_txt = f"sim={r.get('score', 0):.3f}" if r.get('score') is not None else ""
                        attr_txt = f", attr={r.get('attr_matches',0)}/{r.get('attr_total',0)}" if r.get('attr_total',0) else ""
                        final_txt = f", final={r.get('final_score',0):.3f}" if r.get('final_score') is not None else ""
                        c.caption(f"{sim_txt}{attr_txt}{final_txt}")
                else:
                    st.write("No visually similar images found.")
        else:
            st.info("Upload a reference image to get visual recommendations, or click 'Show manual attributes' to stay with manual-only mode.")
if st.button("Force Rebuild Embeddings"):
    if os.path.exists(EMBED_PATH): os.remove(EMBED_PATH)
    if os.path.exists(FILES_PATH): os.remove(FILES_PATH)
    st.cache_resource.clear()
    st.rerun()
st.write("Total images found:", len(list_image_files(OUTFIT_IMAGES_DIR)))
st.write("Total embeddings:", embs.shape[0])
