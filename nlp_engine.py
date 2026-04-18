try:
    import spacy
except ImportError:
    spacy = None

try:
    from transformers import pipeline
except ImportError:
    pipeline = None

class NLPEngine:
    def __init__(self):
        # We will use a lightweight sentiment pipeline
        try:
            if pipeline:
                self.sentiment_analyzer = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
            else:
                self.sentiment_analyzer = None
        except Exception as e:
            print(f"Warning: Could not load transformers pipeline. Using fallback. {e}")
            self.sentiment_analyzer = None

        # Try loading spacy model, if not, we use basic matching
        try:
            if spacy:
                self.nlp = spacy.load("en_core_web_sm")
            else:
                self.nlp = None
        except Exception:
            self.nlp = None

        # Common competitors and objections for simple matching
        self.known_competitors = ["salesforce", "hubspot", "zoho", "pipedrive", "oracle", "sap"]
        self.known_objections = ["price", "pricing", "cost", "expensive", "budget", "security", "competitor", "feature", "time", "complex"]

    def extract_info(self, text):
        text_lower = text.lower()
        
        # 1. Sentiment
        sentiment_label = "Neutral"
        sentiment_score = 0.5
        if self.sentiment_analyzer:
            try:
                res = self.sentiment_analyzer(text)[0]
                sentiment_label = res['label']
                sentiment_score = res['score'] if sentiment_label == "POSITIVE" else 1 - res['score']
            except:
                pass
                
        # 2. Competitors
        found_competitors = [comp for comp in self.known_competitors if comp in text_lower]
        
        # 3. Objections
        found_objections = [obj for obj in self.known_objections if obj in text_lower]
        
        # 4. Risk Score (simple heuristic)
        risk_score = "Low"
        if sentiment_score < 0.4 or found_competitors or len(found_objections) > 1:
            risk_score = "High"
        elif sentiment_score < 0.6 or found_objections:
            risk_score = "Medium"
            
        return {
            "Sentiment": f"{sentiment_label.capitalize()} ({sentiment_score:.2f})",
            "Competitors": ", ".join(found_competitors).title() if found_competitors else "None",
            "Objections": ", ".join(found_objections).title() if found_objections else "None",
            "Risk_Score": risk_score
        }

if __name__ == "__main__":
    engine = NLPEngine()
    res = engine.extract_info("Client worried about pricing and competitor Salesforce. They think it's too expensive.")
    print(res)
