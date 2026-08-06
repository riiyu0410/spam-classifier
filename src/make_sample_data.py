"""
Generates a small synthetic sample dataset so the pipeline runs out of the box.
Replace data/sample_spam.csv with a real dataset (e.g. UCI SMS Spam Collection,
Enron-Spam, or SpamAssassin corpus) for real-world accuracy.
"""
import pandas as pd
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SPAM_SAMPLES = [
    "WINNER!! You have been selected to receive a $1000 cash prize! Click here now!",
    "Congratulations! You've won a free vacation to the Bahamas! Claim now!!!",
    "URGENT: Your account will be suspended. Verify your details immediately at this link.",
    "Get rich quick! Work from home and earn $5000 per week guaranteed!",
    "FREE VIAGRA! Limited time offer, order now and save 90% off retail price!",
    "You have 1 new voicemail. Click here to claim your prize of $10000 now!",
    "Hot singles in your area are waiting to chat with you! Click now!",
    "Lower your mortgage rate today! No credit check required, apply now!",
    "Your PayPal account has been limited. Click here to verify your identity now.",
    "Buy cheap replica watches, rolex, luxury brands 80% off, free shipping!",
    "CONGRATULATIONS! You are our lucky winner of an iPhone 15! Claim your prize!",
    "Make money fast! No experience needed! Sign up now and start earning today!",
    "Your loan has been pre-approved! Get up to $50000 cash in 24 hours!",
    "Enlarge your... guaranteed results in just 2 weeks! Order now!",
    "Nigerian prince needs your help transferring $10 million, reply for details.",
    "Act now! Stock price about to explode! Buy before market close today!",
    "Claim your free gift card worth $500, just complete this short survey!",
    "Weight loss miracle pill! Lose 20 pounds in a week guaranteed!",
    "Your computer has a virus! Download our antivirus software now to fix it.",
    "Limited time offer: Refinance your home and save thousands! Call now!",
]

HAM_SAMPLES = [
    "Hey, are we still on for lunch tomorrow at noon?",
    "Please find attached the quarterly report for your review.",
    "Can you send me the meeting notes from yesterday's call?",
    "Happy birthday! Hope you have a wonderful day with family.",
    "The project deadline has been moved to next Friday, please plan accordingly.",
    "Thanks for your help earlier, I really appreciate it.",
    "Reminder: dentist appointment tomorrow at 3pm.",
    "Let's catch up over coffee this weekend if you're free.",
    "I've reviewed the document and left some comments, take a look when you can.",
    "The flight has been delayed by two hours, new arrival time is 6pm.",
    "Could you please resend the invoice for last month?",
    "Great job on the presentation today, the client was impressed.",
    "Don't forget to submit your timesheet by end of day Friday.",
    "Looking forward to seeing you at the conference next week.",
    "The package was delivered this morning, thanks for the quick shipping.",
    "Can we reschedule our 1:1 to Thursday instead of Wednesday?",
    "Attached is the updated budget spreadsheet for Q3.",
    "Thanks for the recommendation, I'll check out that restaurant.",
    "Just checking in to see how the project is progressing.",
    "Please review and sign the attached contract at your earliest convenience.",
]


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = [{"label": "spam", "text": t} for t in SPAM_SAMPLES] + [
        {"label": "ham", "text": t} for t in HAM_SAMPLES
    ]
    df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
    out_path = DATA_DIR / "sample_spam.csv"
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
