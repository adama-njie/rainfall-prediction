import os

# Define the base project structure
PROJECT_STRUCTURE = [
    "data/raw",
    "data/processed",
    "notebooks",
    "src/data",
    "src/features",
    "src/models",
]

# Files to create (empty if they don't exist)
FILES = [
    "src/__init__.py",
    "src/data/__init__.py",
    "src/features/__init__.py",
    "src/models/__init__.py",
    "requirements.txt",
    ".gitignore",
    "README.md",
]

def create_folders():
    for folder in PROJECT_STRUCTURE:
        os.makedirs(folder, exist_ok=True)
        print(f"✅ Created folder: {folder}")

def create_files():
    for file_path in FILES:
        if not os.path.exists(file_path):
            with open(file_path, "w", encoding="utf-8") as f:
                # Add minimal content for certain files
                if file_path == "README.md":
                    f.write("# Rainfall Prediction Project\n\nProject scaffold initialized.\n")
                elif file_path == "requirements.txt":
                    f.write(
                        "pandas==2.2.2\n"
                        "numpy==1.26.4\n"
                        "scikit-learn==1.5.1\n"
                        "matplotlib==3.9.0\n"
                        "seaborn==0.13.2\n"
                        "jupyter==1.0.0\n"
                        "notebook==7.2.2\n"
                    )
                elif file_path == ".gitignore":
                    f.write(
                        "__pycache__/\n"
                        ".vscode/\n"
                        "data/raw/*\n"
                        "data/processed/*\n"
                        "*.pyc\n"
                        "*.pyo\n"
                        "*.pkl\n"
                        "*.zip\n"
                        ".DS_Store\n"
                    )
            print(f"✅ Created file: {file_path}")
        else:
            print(f"ℹ️ File already exists: {file_path}")

if __name__ == "__main__":
    create_folders()
    create_files()
    print("\n🎉 Project structure initialized successfully.")
