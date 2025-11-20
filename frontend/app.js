const imageInput = document.getElementById("image-input");
const imagePreview = document.getElementById("image-preview");
const previewSection = document.getElementById("preview-section");
const captionButton = document.getElementById("caption-button");
const statusEl = document.getElementById("status");
const resultSection = document.getElementById("result-section");
const captionText = document.getElementById("caption-text");

const API_URL = "http://127.0.0.1:8000/caption";

let selectedFile = null;

imageInput.addEventListener("change", (event) => {
  const file = event.target.files[0];
  if (!file) {
    previewSection.hidden = true;
    captionButton.disabled = true;
    return;
  }

  selectedFile = file;
  const reader = new FileReader();
  reader.onload = (e) => {
    imagePreview.src = e.target.result;
    previewSection.hidden = false;
    resultSection.hidden = true;
    captionButton.disabled = false;
  };
  reader.readAsDataURL(file);
});

captionButton.addEventListener("click", async () => {
  if (!selectedFile) return;

  captionButton.disabled = true;
  statusEl.textContent = "Generating caption...";
  captionText.textContent = "";
  resultSection.hidden = true;

  const formData = new FormData();
  formData.append("file", selectedFile);

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      const errorData = await response.json().catch(() => ({}));
      throw new Error(errorData.detail || "Failed to get caption");
    }

    const data = await response.json();
    captionText.textContent = data.caption || "No caption returned.";
    resultSection.hidden = false;
    statusEl.textContent = "";
  } catch (error) {
    console.error(error);
    statusEl.textContent = `Error: ${error.message}`;
  } finally {
    captionButton.disabled = !selectedFile;
  }
});
