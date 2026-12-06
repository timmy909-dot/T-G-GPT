
const API_URL = "http://localhost:8000/chat";

let chats = JSON.parse(
  localStorage.getItem("tg_chats") || "[]"
);

let currentChat = null;
let isSending = false;

function saveChats() {
  localStorage.setItem("tg_chats", JSON.stringify(chats));
}

function newChat() {
  currentChat = Date.now();

  chats.unshift({
    id: currentChat,
    title: "새 대화",
    messages: []
  });

  saveChats();
  renderChat();
  renderHistory();

  document.getElementById("userInput").focus();
  document.getElementById("sidebar").classList.remove("open");
}

function getCurrentChat() {
  return chats.find(c => c.id === currentChat);
}

function renderHistory() {
  const list = document.getElementById("historyList");
  list.innerHTML = "";

  chats.forEach(chat => {
    const item = document.createElement("div");
    item.className = "history-item" +
      (chat.id === currentChat ? " active" : "");

    const title = document.createElement("span");
    title.textContent = chat.title;
    title.style.flex = "1";
    title.style.overflow = "hidden";
    title.style.textOverflow = "ellipsis";
    title.onclick = () => openChat(chat.id);

    const del = document.createElement("button");
    del.className = "delete-chat";
    del.textContent = "×";
    del.setAttribute("aria-label", "대화 삭제");
    del.onclick = e => {
      e.stopPropagation();
      deleteChat(chat.id);
    };

    item.append(title, del);
    list.appendChild(item);
  });
}

function openChat(id) {
  currentChat = id;
  renderChat();
  renderHistory();
  document.getElementById("sidebar").classList.remove("open");
}

function deleteChat(id) {
  chats = chats.filter(c => c.id !== id);

  if (currentChat === id) currentChat = null;

  saveChats();
  renderHistory();
  renderChat();
}

function renderChat() {
  const chat = getCurrentChat();
  const messages = document.getElementById("messages");
  const welcome = document.getElementById("welcome");

  messages.innerHTML = "";

  if (!chat || chat.messages.length === 0) {
    welcome.style.display = "block";
    return;
  }

  welcome.style.display = "none";

  chat.messages.forEach(message => {
    addMessageElement(message.role, message.text);
  });
}

function addMessageElement(role, text) {
  const messages = document.getElementById("messages");
  const row = document.createElement("div");
  row.className = "message " + role;

  if (role === "assistant") {
    const icon = document.createElement("div");
    icon.className = "message-icon";
    icon.textContent = "T&G";
    row.appendChild(icon);
  }

  const content = document.createElement("div");
  content.className = "message-content";
  content.textContent = text;

  row.appendChild(content);
  messages.appendChild(row);

  const area = document.getElementById("chatArea");
  area.scrollTop = area.scrollHeight;
}

async function sendMessage() {
  const input = document.getElementById("userInput");
  const text = input.value.trim();

  if (!text || isSending) return;

  if (!currentChat) newChat();

  const chat = getCurrentChat();

  chat.messages.push({
    role: "user",
    text
  });

  if (chat.title === "새 대화") {
    chat.title = text.slice(0, 25);
  }

  input.value = "";
  input.style.height = "auto";

  isSending = true;
  renderChat();
  renderHistory();

  const sendButton = document.querySelector(".send-button");
  sendButton.disabled = true;

  const loadingMessage = {
    role: "assistant",
    text: "답변을 생성하고 있어요..."
  };

  chat.messages.push(loadingMessage);
  renderChat();

  try {
    const response = await fetch(API_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ message: text })
    });

    if (!response.ok) {
      throw new Error("서버 응답 오류: " + response.status);
    }

    const data = await response.json();

    loadingMessage.text = data.answer || "답변이 비어 있어요.";
  } catch (error) {
    loadingMessage.text =
      "AI 서버에 연결하지 못했어요. 서버가 실행 중인지 확인해 주세요.";
    console.error(error);
  } finally {
    isSending = false;
    sendButton.disabled = false;
    saveChats();
    renderChat();
    renderHistory();
  }
}

function handleKey(event) {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage();
  }
}

function toggleSidebar() {
  document.getElementById("sidebar").classList.toggle("open");
}

document.getElementById("userInput").addEventListener(
  "input",
  function() {
    this.style.height = "auto";
    this.style.height = Math.min(this.scrollHeight, 140) + "px";
  }
);

renderHistory();
renderChat();
