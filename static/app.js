const form = document.querySelector("form");
const input = document.getElementById("image");
const preview = document.getElementById("local-preview");
const button = form.querySelector("button");
const status = form.querySelector(".status");

input.addEventListener("change", () => {
  const file = input.files[0];
  input.setCustomValidity(file && file.size > 5 * 1024 * 1024 ? "Choose an image under 5 MB." : "");
  input.reportValidity();
  preview.hidden = true;
  if (!file) return;
  const reader = new FileReader(); // data: URI, which the content security policy allows
  reader.onload = () => { preview.src = reader.result; preview.hidden = false; };
  reader.readAsDataURL(file);
});

form.addEventListener("submit", () => {
  button.disabled = true;
  status.hidden = false;
});

// Restore the form when the page comes back from the browser's history cache.
window.addEventListener("pageshow", () => {
  button.disabled = false;
  status.hidden = true;
});
