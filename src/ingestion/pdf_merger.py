import fitz
import os

input_folder = "data/input"
output_folder = "data/combined"
output_file = os.path.join(output_folder, "combined_tender.pdf")

os.makedirs(output_folder, exist_ok=True)

merged_pdf = fitz.open()

pdf_files = [
    file_name
    for file_name in os.listdir(input_folder)
    if file_name.lower().endswith(".pdf")
]

for file_name in pdf_files:
    file_path = os.path.join(input_folder, file_name)

    pdf = fitz.open(file_path)
    merged_pdf.insert_pdf(pdf)
    pdf.close()

merged_pdf.save(output_file)
merged_pdf.close()

print(f"PDFs merged successfully: {output_file}")