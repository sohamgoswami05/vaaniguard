export async function compressImageForUpload(
  file: File,
  maxDim = 768,
  quality = 0.82
): Promise<File> {
  if (!file.type.startsWith("image/") || file.type === "image/gif") {
    return file;
  }

  try {
    const bitmap = await createImageBitmap(file);
    try {
      const { width, height } = bitmap;
      const longest = Math.max(width, height);
      const needsResize = longest > maxDim;

      if (!needsResize && file.type === "image/jpeg") {
        return file;
      }

      const scale = needsResize ? maxDim / longest : 1;
      const targetW = Math.max(1, Math.round(width * scale));
      const targetH = Math.max(1, Math.round(height * scale));

      const canvas = document.createElement("canvas");
      canvas.width = targetW;
      canvas.height = targetH;

      const ctx = canvas.getContext("2d");
      if (!ctx) {
        return file;
      }

      // Composite transparent PNG/WebP safely onto white background for JPEG output
      ctx.fillStyle = "#FFFFFF";
      ctx.fillRect(0, 0, targetW, targetH);
      ctx.drawImage(bitmap, 0, 0, targetW, targetH);

      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob(resolve, "image/jpeg", quality)
      );
      if (!blob) {
        return file;
      }

      const baseName = file.name.replace(/\.[^.]+$/, "") || "upload";
      return new File([blob], `${baseName}.jpg`, {
        type: "image/jpeg",
        lastModified: Date.now(),
      });
    } finally {
      bitmap.close();
    }
  } catch {
    return file;
  }
}
