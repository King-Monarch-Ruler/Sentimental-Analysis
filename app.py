import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
from sentiment_model import SentimentModel

class SentimentApp:
    def __init__(self, root):
        self.model = SentimentModel()

        root.title("Sentiment Analysis Desktop App")
        root.geometry("600x400")

        # Text input
        self.label = tk.Label(root, text="Enter text:", font=("Arial", 14))
        self.label.pack(pady=10)

        self.textbox = tk.Text(root, height=5, width=60)
        self.textbox.pack(pady=10)

        self.button = tk.Button(root, text="Analyze Text", command=self.analyze_text, font=("Arial", 12))
        self.button.pack(pady=10)

        # Dataset upload
        self.upload_button = tk.Button(root, text="Upload Dataset (CSV)", command=self.upload_dataset, font=("Arial", 12))
        self.upload_button.pack(pady=10)

        # Results
        self.result = tk.Label(root, text="", font=("Arial", 14), fg="blue")
        self.result.pack(pady=10)

    def analyze_text(self):
        text = self.textbox.get("1.0", tk.END).strip()
        if text:
            sentiment = self.model.predict(text)
            self.result.config(text=f"Sentiment: {sentiment}")
        else:
            messagebox.showwarning("Input Error", "Please enter some text.")

    def upload_dataset(self):   # <-- fixed indentation
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if file_path:
            try:
                df = pd.read_csv(file_path)
                text_column = df.columns[0]
                sample_text = str(df[text_column].iloc[0]).lower()

                # Detect dataset type
                col_name = text_column.lower()
                if any(word in col_name for word in ["review", "feedback", "comment", "rating"]):
                    dataset_type = "Product Reviews / Feedback"
                elif any(word in col_name for word in ["tweet", "post", "message"]):
                    dataset_type = "Social Media Posts"
                elif any(word in col_name for word in ["article", "headline", "content"]):
                    dataset_type = "News / Articles"
                elif any(word in col_name for word in ["food", "dish", "menu", "recipe", "cuisine"]):
                    dataset_type = "Food Dataset"
                elif "#" in sample_text or "@" in sample_text:
                    dataset_type = "Social Media Posts"
                else:
                    dataset_type = "General Text Dataset"

                # Ask user to confirm
                confirm = messagebox.askyesno(
                    "Confirm Dataset Type",
                    f"It looks like this dataset is: {dataset_type}\n\nDo you want to proceed with analysis?"
                )

                if not confirm:
                    messagebox.showinfo("Cancelled", "Analysis cancelled. Please upload another dataset.")
                    return

                # Run analysis
                analyzed_df, details = self.model.analyze_dataset(df, text_column)

                summary = (
                    f"Dataset Type: {dataset_type}\n"
                    f"Total: {details['total']}\n"
                    f"Positive: {details['positive']} ({details['positive_percent']}%)\n"
                    f"Negative: {details['negative']} ({details['negative_percent']}%)"
                )
                self.result.config(text=summary)

                # Save results
                output_path = file_path.replace(".csv", "_analyzed.csv")
                analyzed_df.to_csv(output_path, index=False)
                messagebox.showinfo("Success", f"Results saved to:\n{output_path}")

            except Exception as e:
                messagebox.showerror("Error", f"Failed to analyze dataset:\n{e}")

if __name__ == "__main__":
    root = tk.Tk()
    app = SentimentApp(root)
    root.mainloop()