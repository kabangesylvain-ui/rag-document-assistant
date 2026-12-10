import streamlit as st
import httpx
import os
import json

API_URL = os.getenv("API_URL", "http://localhost:8010")

st.set_page_config(page_title="RAG Multimodal", layout="wide")
st.title("🔍 Recherche Multimodale (Texte + Image)")

# --- BARRE LATERALE : FILTRES ---
st.sidebar.header("🎛️ Filtres")
filter_doc = st.sidebar.text_input("Document (ID)", "")
filter_modality = st.sidebar.selectbox("Modalité", ["Toutes", "Texte", "Image"])
filter_page_min = st.sidebar.number_input("Page min", min_value=0, value=0)
filter_page_max = st.sidebar.number_input("Page max", min_value=0, value=100)
# --------------------------------

# --- ONGLETS ---
tab_text, tab_image = st.tabs(["💬 Recherche par texte", "🖼️ Recherche par image"])

# ==========================================
# ONGLET 1 : RECHERCHE PAR TEXTE
# ==========================================
with tab_text:
    query = st.text_input("Posez votre question sur le corpus :", "Que montre le schéma de test ?")
    
    if st.button("Rechercher", key="btn_text"):
        if not query.strip():
            st.warning("Veuillez entrer une question.")
        else:
            with st.spinner("Recherche et génération en cours..."):
                try:
                    payload = {
                        "query": query,
                        "top_k": 5,
                        "filter_doc": filter_doc if filter_doc else None,
                        "filter_modality": filter_modality if filter_modality != "Toutes" else None,
                        "filter_page_min": filter_page_min if filter_page_min > 0 else None,
                        "filter_page_max": filter_page_max if filter_page_max < 100 else None
                    }
                    
                    r = httpx.post(f"{API_URL}/search", json=payload, timeout=300)
                    r.raise_for_status()
                    data = r.json()
                    
                    st.subheader("💡 Réponse générée")
                    st.success(data["answer"])
                    
                    # --- BOUTON EXPORT JSON ---
                    st.download_button(
                        label="📥 Télécharger la réponse (JSON)",
                        data=json.dumps(data, ensure_ascii=False, indent=2),
                        file_name="reponse_ragmm.json",
                        mime="application/json"
                    )
                    # --------------------------
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.subheader("📄 Sources textuelles")
                        if not data["text_sources"]:
                            st.write("Aucune source textuelle.")
                        for src in data["text_sources"]:
                            score = src.get("score", 0)
                            st.info(f"**{src['id']}** (page {src['page']}) — Score : {score:.3f}\n\n{src['snippet']}...")
                            
                            # --- LIEN VERS LE DOCUMENT (CU-5) ---
                            # On extrait le doc_id depuis l'ID du passage (ex: doc_xxx_pass0000 -> doc_xxx)
                            doc_id_from_src = src['id'].split('_pass')[0]
                            st.markdown(f"[📂 Ouvrir le document source (page {src['page']})]({API_URL}/document/{doc_id_from_src})")
                            # ------------------------------------
                    
                    with col2:
                        st.subheader("🖼️ Illustrations citées")
                        if not data["image_sources"]:
                            st.write("Aucune image citée.")
                        for src in data["image_sources"]:
                            score = src.get("score", 0)
                            st.write(f"**{src['id']}** (page {src['page']}) — Score : {score:.3f}")
                            try:
                                img = httpx.get(f"{API_URL}/image/{src['id']}", timeout=30)
                                if img.status_code == 200:
                                    st.image(img.content, width=400)
                                    
                                    # --- Description VLM ---
                                    vlm_desc = src.get("vlm_description", "")
                                    if vlm_desc:
                                        st.caption(f"🤖 Description par l'IA : *{vlm_desc}*")
                                    
                                    # --- Analyse VQA ---
                                    vqa = src.get("vqa_analysis", {})
                                    if vqa:
                                        with st.expander("🔍 Analyse détaillée de l'image (VQA)"):
                                            for question, reponse in vqa.items():
                                                st.write(f"**Q:** {question}")
                                                st.write(f"**R:** {reponse}")
                            except Exception as e:
                                st.warning(f"Impossible de charger l'image : {e}")
                except Exception as e:
                    st.error(f"Erreur : {e}")

# ==========================================
# ONGLET 2 : RECHERCHE PAR IMAGE (CU-3)
# ==========================================
with tab_image:
    st.write("Soumettez une image pour retrouver les illustrations similaires et les passages associés.")
    uploaded_file = st.file_uploader("Choisissez une image", type=["png", "jpg", "jpeg"])
    
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Image soumise", width=300)
        
        if st.button("Rechercher par image", key="btn_img"):
            with st.spinner("Recherche visuelle en cours..."):
                try:
                    files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                    r = httpx.post(f"{API_URL}/search/image", files=files, timeout=300)
                    r.raise_for_status()
                    data = r.json()
                    
                    st.subheader("🖼️ Images similaires trouvées")
                    if not data.get("hits"):
                        st.warning("Aucune image similaire trouvée.")
                    for hit in data["hits"]:
                        payload = hit.get("payload", {})
                        img_id = payload.get("image_id", "")
                        score = hit.get("score", 0)
                        st.write(f"**{img_id}** — Score : {score:.3f}")
                        try:
                            img = httpx.get(f"{API_URL}/image/{img_id}", timeout=30)
                            if img.status_code == 200:
                                st.image(img.content, width=300)
                        except:
                            pass
                except Exception as e:
                    st.error(f"Erreur : {e}")