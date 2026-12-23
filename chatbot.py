"""Logique du chatbot e-commerce : intention (DistilBERT) + base fictive + contexte."""
import json
import re

SEUIL = 0.70  # en dessous, le bot demande de reformuler

COMMANDES = {
    "12345": {"produit": "Running Shoes", "statut": "shipped", "livraison": "December 26", "total": 59.99},
    "23456": {"produit": "Smartphone X", "statut": "processing", "livraison": "December 29", "total": 299.00},
    "34567": {"produit": "Backpack", "statut": "delivered", "livraison": "December 15", "total": 35.50},
}

PRODUITS = {
    "running shoes": {"prix": 59.99, "stock": 12, "info": "Lightweight shoes, sizes 36 to 45."},
    "smartphone": {"prix": 299.00, "stock": 0, "info": "6.5-inch screen, 128 GB."},
    "backpack": {"prix": 35.50, "stock": 30, "info": "25 L, water resistant."},
    "headphones": {"prix": 45.00, "stock": 8, "info": "Wireless, 30-hour battery."},
}

INCOMPRIS = ("Sorry, I didn't understand. I can help with products, orders, "
             "delivery, returns and payments.")

INTENTS_COMMANDE = {
    "track_order", "track_delivery", "delivery_time", "delivery_issue", "cancel_order",
    "change_order", "request_invoice", "refund_status", "request_refund", "return_product",
    "return_product_online", "return_product_in_store", "exchange_product",
    "exchange_product_in_store", "damaged_delivery", "missing_item", "wrong_item",
}

INTENTS_PRODUIT = {"availability", "availability_online", "availability_in_store", "product_information"}


def repondre_commande(intent, numero):
    c = COMMANDES.get(numero)
    if c is None:
        return f"I can't find order {numero}. Please check the number."
    debut = f"Order {numero} ({c['produit']}, ${c['total']:.2f})"
    livree = c["statut"] == "delivered"

    if intent in {"track_order", "track_delivery", "delivery_time", "delivery_issue"}:
        if livree:
            return f"{debut} was delivered on {c['livraison']}."
        return f"{debut} is {c['statut']}. Expected delivery: {c['livraison']}."
    if intent == "cancel_order":
        if c["statut"] == "processing":
            return f"{debut} can be cancelled. A cancellation request has been recorded (demo)."
        return f"{debut} is already {c['statut']}, so it can't be cancelled. You can return it after delivery."
    if intent == "change_order":
        if c["statut"] == "processing":
            return f"{debut} can still be changed. What would you like to modify? An agent will confirm."
        return f"{debut} is already {c['statut']} and can't be changed."
    if intent == "request_invoice":
        return f"The invoice for {debut} will be sent to your email address (demo)."
    if intent == "refund_status":
        return f"No refund is recorded yet for {debut}."
    # retours, échanges, remboursements, problèmes à la livraison
    if not livree:
        return f"{debut} is not delivered yet. Please contact us again once you receive it."
    return f"I have opened a {intent.replace('_', ' ')} request for {debut} (demo)."


def trouver_produit(message):
    m = message.lower()
    return next((nom for nom in PRODUITS if nom in m), None)


def repondre_produit(nom):
    p = PRODUITS[nom]
    stock = f"in stock ({p['stock']} units)" if p["stock"] else "currently out of stock"
    return f"{nom.title()}: ${p['prix']:.2f}, {stock}. {p['info']}"


class Chatbot:
    def __init__(self, classifieur, chemin_reponses="reponses.json"):
        self.clf = classifieur
        with open(chemin_reponses, encoding="utf-8") as f:
            self.reponses = json.load(f)
        self.attente = None  # ("commande" ou "produit", intention)

    def repondre(self, message):
        """Retourne (réponse, intention, confiance)."""
        numero = re.search(r"\b\d{5}\b", message)
        numero = numero.group() if numero else None
        produit = trouver_produit(message)

        # suite d'une question posée au tour précédent
        if self.attente:
            genre, intent = self.attente
            if genre == "commande" and numero:
                self.attente = None
                return repondre_commande(intent, numero), intent, 1.0
            if genre == "produit" and produit:
                self.attente = None
                return repondre_produit(produit), intent, 1.0

        # texte sans mots anglais connus (ex. "asdfgh") : on ne le classe pas
        mots = re.findall(r"[a-z]+", message.lower())
        vocab = self.clf.tokenizer.get_vocab()
        if mots and sum(m in vocab for m in mots) / len(mots) < 0.5:
            return INCOMPRIS, "unknown", 0.0

        r = self.clf(message, truncation=True, max_length=32)[0]
        intent, score = r["label"], r["score"]

        if score < SEUIL:
            if numero:
                return repondre_commande("track_order", numero), "track_order", score
            if produit:  # produit cité mais intention incertaine
                return repondre_produit(produit), "product_information", score
            return INCOMPRIS, "unknown", score

        self.attente = None
        if intent in INTENTS_COMMANDE:
            if numero:
                return repondre_commande(intent, numero), intent, score
            self.attente = ("commande", intent)
            return "Sure. What is your 5-digit order number?", intent, score
        if intent in INTENTS_PRODUIT:
            if produit:
                return repondre_produit(produit), intent, score
            self.attente = ("produit", intent)
            liste = ", ".join(PRODUITS)
            return f"Which product? We have: {liste}.", intent, score

        return self.reponses.get(intent, "Let me connect you with an agent."), intent, score
