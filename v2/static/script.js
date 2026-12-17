document.addEventListener("DOMContentLoaded", () => {
    // Head the diary page with today's date.
    const date = document.getElementById("diary-date");
    date.textContent = new Date().toLocaleDateString("en", { weekday: "long", month: "long", day: "numeric" });

    // While the picture is painted, say so on the button and show the wait.
    const form = document.getElementById("diary-form");
    form.addEventListener("submit", () => {
        const button = form.querySelector(".paint");
        button.disabled = true;
        button.textContent = button.dataset.busyLabel;
        document.body.classList.add("is-busy");
        document.querySelector(".busy-note").hidden = false;
    });
});
