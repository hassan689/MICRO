from .models import Candidate

# ILLUSTRATIVE VALUES for testing the sliders only (prices follow the briefing guide;
# on-resistance and stock are placeholders). Replace with your real Module 3/4 output.
SAMPLE_CANDIDATES = [
    Candidate(part="BS170", price_usd=0.19, rds_on_ohm=5.0, stock=25000, quote_age_days=5),
    Candidate(part="ZVN4206A", price_usd=0.44, rds_on_ohm=1.0, stock=4000, quote_age_days=10),
    Candidate(
        part="ZVN3306A", price_usd=0.33, rds_on_ohm=5.0, stock=1200, quote_age_days=72,
        flags=["missing power dissipation (PD): check datasheet"],
    ),
    Candidate(part="VN10LP", price_usd=0.54, rds_on_ohm=5.0, stock=800, quote_age_days=8),
]