const fs = require('fs');

async function testUpload() {
    try {
        const formData = new FormData();
        // create a dummy image file
        const buffer = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNkYAAAAAYAAjCB0C8AAAAASUVORK5CYII=", "base64");
        const blob = new Blob([buffer], { type: "image/png" });
        formData.append("file", blob, "test.png");

        const res = await fetch("http://127.0.0.1:8000/api/analyze/upload", {
            method: "POST",
            body: formData
        });

        const text = await res.text();
        console.log("Status:", res.status);
        console.log("Response:", text.substring(0, 500));
    } catch (e) {
        console.error("Fetch failed:", e.message);
    }
}
testUpload();
