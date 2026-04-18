import pandas as pd
import numpy as np
import random
import os

def generate_mock_data(num_samples=200):
    np.random.seed(42)
    random.seed(42)

    companies = [f"Company_{i}" for i in range(1, 100)]
    industries = ["SaaS", "Finance", "Healthcare", "Retail", "Manufacturing", "Education"]
    stages = ["Discovery", "Demo", "Proposal", "Negotiation", "Closed Won", "Closed Lost"]
    objection_types = ["Price", "Competitor", "Security", "Budget", "Missing Feature", "None"]
    best_strategies = ["ROI Pitch", "Case Study", "Trust Proof", "Discount Offer", "Feature Roadmap", "None"]
    
    data = []
    for i in range(1, num_samples + 1):
        industry = random.choice(industries)
        deal_size = np.random.randint(10000, 250000)
        
        # Correlate features with win/loss
        is_won = np.random.rand() > 0.4
        
        if is_won:
            stage = "Closed Won"
            sentiment = np.random.uniform(0.6, 1.0)
            objections = np.random.randint(0, 3)
            competitor = "No" if np.random.rand() > 0.3 else "Yes"
            days = np.random.randint(15, 45)
            last_activity = np.random.randint(1, 5)
            engagement = np.random.randint(70, 100)
            final_status = "Won"
        else:
            stage = "Closed Lost"
            sentiment = np.random.uniform(0.1, 0.5)
            objections = np.random.randint(2, 6)
            competitor = "Yes" if np.random.rand() > 0.2 else "No"
            days = np.random.randint(40, 120)
            last_activity = np.random.randint(5, 30)
            engagement = np.random.randint(20, 60)
            final_status = "Lost"
            
        calls = np.random.randint(1, 10)
        emails = np.random.randint(2, 20)
        meetings = np.random.randint(1, 5)
        pricing_issue = "Yes" if "Price" in objection_types or np.random.rand() > 0.7 else "No"
        stakeholders = np.random.randint(1, 8)
        rep_exp = np.random.randint(1, 10)
        won_prev = np.random.randint(0, 30)
        obj_type = random.choice(objection_types)
        best_strat = random.choice(best_strategies)

        data.append([
            i, random.choice(companies), industry, deal_size, stage, calls, emails,
            meetings, round(sentiment, 2), objections, competitor, pricing_issue,
            stakeholders, days, last_activity, engagement, rep_exp, won_prev,
            final_status, obj_type, best_strat
        ])

    cols = [
        "deal_id", "company_name", "industry", "deal_size", "stage", "calls_count",
        "emails_count", "meetings_count", "sentiment_score", "objections_count",
        "competitor_mentioned", "pricing_issue", "stakeholder_count", "days_in_pipeline",
        "last_activity_days", "engagement_score", "rep_experience", "won_previous_deals",
        "final_status", "objection_type", "best_strategy"
    ]

    df = pd.DataFrame(data, columns=cols)
    
    # Save the dataframe
    os.makedirs("data", exist_ok=True)
    df.to_csv("data/deal_intelligence_dataset.csv", index=False)
    print("Dataset generated successfully at data/deal_intelligence_dataset.csv")

if __name__ == "__main__":
    generate_mock_data(300)
