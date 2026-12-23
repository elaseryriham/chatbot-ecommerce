"""Interface Streamlit du chatbot e-commerce."""
import os
from pathlib import Path

import streamlit as st
from transformers import pipeline

from chatbot import COMMANDES, PRODUITS, Chatbot

DOSSIER = Path(__file__).parent
MODELE = os.getenv("MODELE", "rihamelasery/chatbot-ecommerce-distilbert")  # dossier local ou dépôt Hugging Face

st.set_page_config(page_title="ShopBot", page_icon="🛒")


@st.cache_resource(show_spinner="Loading the model...")
def charger_modele():
    return pipeline("text-classification", model=MODELE)


if "bot" not in st.session_state:  # un bot par visiteur (il garde le contexte)
    st.session_state.bot = Chatbot(charger_modele(), DOSSIER / "reponses.json")
    st.session_state.messages = []

with st.sidebar:
    st.header("Demo data")
    st.write("**Orders:** " + ", ".join(COMMANDES))
    st.write("**Products:** " + ", ".join(PRODUITS))
    details = st.toggle("Show intent and confidence")
    if st.button("New conversation"):
        del st.session_state.bot
        st.rerun()

st.title("🛒 ShopBot")
st.caption("Orders, products, delivery, returns and payments. Demo with fictitious data.")

EXEMPLES = ["Where is my order?", "How much is the backpack?", "I want to return a product"]
choix = None
for colonne, texte in zip(st.columns(len(EXEMPLES)), EXEMPLES):
    if colonne.button(texte):
        choix = texte

saisie = st.chat_input("Type your message in English...") or choix
if saisie:
    reponse, intent, score = st.session_state.bot.repondre(saisie)
    st.session_state.messages.append({"role": "user", "texte": saisie})
    st.session_state.messages.append(
        {"role": "assistant", "texte": reponse, "info": f"{intent} · {score:.0%}"})

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        if m["role"] == "user":
            st.text(m["texte"])
        else:
            st.markdown(m["texte"].replace("$", "\\$"))
        if details and "info" in m:
            st.caption(m["info"])
