(() => {
    const form = document.getElementById("chat-form");
    const questionInput = document.getElementById("question-input");
    const convIdInput = document.getElementById("conversation-id");
    const csrfInput = document.getElementById("csrf-token");
    const sendBtn = document.getElementById("send-btn");
    const messagesEl = document.getElementById("chat-messages");
    const convListEl = document.getElementById("conversation-list");
    const chatTitleEl = document.getElementById("chat-title");
    const newChatBtn = document.getElementById("new-chat-btn");
    const menuToggle = document.getElementById("menu-toggle");
    const sidebar = document.getElementById("sidebar");

    if (!form) return;

    function createMessageElement(role, content) {
        const row = document.createElement("div");
        row.className = `message-row ${role === "user" ? "user-row" : "bot-row"}`;

        const bubble = document.createElement("div");
        bubble.className = `message-bubble ${role === "user" ? "user" : "bot"}`;

        const roleEl = document.createElement("div");
        roleEl.className = "message-role";
        roleEl.textContent = role === "user" ? "You" : "Medical Assistant";

        const contentEl = document.createElement("div");
        contentEl.className = "message-content";
        contentEl.textContent = content;

        bubble.appendChild(roleEl);
        bubble.appendChild(contentEl);
        row.appendChild(bubble);
        return row;
    }

    function showEmptyState() {
        messagesEl.innerHTML = "";
        const empty = document.createElement("div");
        empty.className = "empty-state";
        empty.id = "empty-state";

        const h2 = document.createElement("h2");
        h2.textContent = "Medical RAG Chatbot";
        const p = document.createElement("p");
        p.textContent = "Ask a medical question below. Your conversations are saved automatically in the sidebar.";

        empty.appendChild(h2);
        empty.appendChild(p);
        messagesEl.appendChild(empty);
    }

    function showError(msg) {
        const existing = document.getElementById("error-banner");
        if (existing) existing.remove();
        const banner = document.createElement("div");
        banner.className = "error-banner";
        banner.id = "error-banner";
        banner.textContent = msg;
        messagesEl.prepend(banner);
    }

    function renderSidebar(conversations, activeId) {
        convListEl.innerHTML = "";
        for (const conv of conversations) {
            const item = document.createElement("div");
            item.className = `conv-item${conv.id === activeId ? " active" : ""}`;
            item.dataset.convId = conv.id;

            const link = document.createElement("a");
            link.href = `/?chat=${encodeURIComponent(conv.id)}`;
            link.className = "conv-link";
            link.dataset.convId = conv.id;
            link.textContent = conv.title;

            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "delete-conv-btn";
            delBtn.dataset.convId = conv.id;
            delBtn.title = "Delete chat";
            delBtn.setAttribute("aria-label", "Delete chat");
            delBtn.textContent = "×";

            item.appendChild(link);
            item.appendChild(delBtn);
            convListEl.appendChild(item);
        }
    }

    async function refreshSidebar(activeId) {
        const res = await fetch("/api/conversations", { credentials: "same-origin" });
        if (!res.ok) return;
        const data = await res.json();
        renderSidebar(data.conversations || [], activeId);
    }

    async function loadConversation(convId) {
        const res = await fetch(`/api/conversations/${encodeURIComponent(convId)}`, {
            credentials: "same-origin",
        });
        if (!res.ok) return;
        const { conversation } = await res.json();
        convIdInput.value = conversation.id;
        chatTitleEl.textContent = conversation.title;
        messagesEl.innerHTML = "";
        if (!conversation.messages || conversation.messages.length === 0) {
            showEmptyState();
        } else {
            for (const msg of conversation.messages) {
                messagesEl.appendChild(createMessageElement(msg.role, msg.content));
            }
            messagesEl.scrollTop = messagesEl.scrollHeight;
        }
        await refreshSidebar(conversation.id);
        window.history.replaceState({}, "", `/?chat=${encodeURIComponent(conversation.id)}`);
        sidebar.classList.remove("open");
    }

    newChatBtn.addEventListener("click", async () => {
        const res = await fetch("/api/conversations", {
            method: "POST",
            credentials: "same-origin",
            headers: { "X-CSRF-Token": csrfInput.value },
        });
        if (!res.ok) return;
        const { conversation } = await res.json();
        convIdInput.value = conversation.id;
        chatTitleEl.textContent = conversation.title;
        showEmptyState();
        await refreshSidebar(conversation.id);
        window.history.replaceState({}, "", `/?chat=${encodeURIComponent(conversation.id)}`);
        questionInput.focus();
        sidebar.classList.remove("open");
    });

    convListEl.addEventListener("click", async (e) => {
        const delBtn = e.target.closest(".delete-conv-btn");
        if (delBtn) {
            e.preventDefault();
            const convId = delBtn.dataset.convId;
            const res = await fetch(`/api/conversations/${encodeURIComponent(convId)}`, {
                method: "DELETE",
                credentials: "same-origin",
                headers: { "X-CSRF-Token": csrfInput.value },
            });
            if (!res.ok) return;
            if (convIdInput.value === convId) {
                convIdInput.value = "";
                chatTitleEl.textContent = "New Chat";
                showEmptyState();
                window.history.replaceState({}, "", "/");
            }
            await refreshSidebar(convIdInput.value);
            return;
        }

        const link = e.target.closest(".conv-link");
        if (link) {
            e.preventDefault();
            await loadConversation(link.dataset.convId);
        }
    });

    if (menuToggle) {
        menuToggle.addEventListener("click", () => {
            sidebar.classList.toggle("open");
        });
    }

    form.addEventListener("submit", async (e) => {
        e.preventDefault();
        const question = questionInput.value.trim();
        if (!question) return;

        const empty = document.getElementById("empty-state");
        if (empty) empty.remove();
        const oldErr = document.getElementById("error-banner");
        if (oldErr) oldErr.remove();

        messagesEl.appendChild(createMessageElement("user", question));
        const typingEl = createMessageElement("assistant", "Thinking...");
        messagesEl.appendChild(typingEl);
        messagesEl.scrollTop = messagesEl.scrollHeight;

        questionInput.value = "";
        sendBtn.disabled = true;

        try {
            const res = await fetch("/api/chat", {
                method: "POST",
                credentials: "same-origin",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({
                    question,
                    conversation_id: convIdInput.value || null,
                }),
            });

            const data = await res.json();
            if (!res.ok) {
                typingEl.remove();
                showError(data.detail || "Failed to generate response.");
                return;
            }

            typingEl.querySelector(".message-content").textContent = data.response;
            if (data.conversation_id) {
                convIdInput.value = data.conversation_id;
                chatTitleEl.textContent = data.title || chatTitleEl.textContent;
                window.history.replaceState({}, "", `/?chat=${encodeURIComponent(data.conversation_id)}`);
                await refreshSidebar(data.conversation_id);
            }
        } catch {
            typingEl.remove();
            showError("Network error while contacting server.");
        } finally {
            sendBtn.disabled = false;
            questionInput.focus();
            messagesEl.scrollTop = messagesEl.scrollHeight;
        }
    });
})();
