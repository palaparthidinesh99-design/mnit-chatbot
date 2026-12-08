document.addEventListener('DOMContentLoaded', () => {
    const chatForm = document.getElementById('chat-form');
    const userInput = document.getElementById('user-input');
    const chatBox = document.getElementById('chat-box');
    const sendButton = document.getElementById('send-button');

    // Initialize chat history array
    let chatHistory = [];

    // Auto-focus input
    userInput.focus();

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const question = userInput.value.trim();
        if (!question) return;

        // 1. Add user message
        addMessage(question, 'user');
        userInput.value = '';
        
        // Disable input while processing
        setLoadingState(true);

        // 2. Add AI loading indicator
        const loadingId = addLoadingIndicator();

        try {
            // 3. Fetch from API
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ 
                    question: question,
                    chat_history: chatHistory
                }),
            });

            const data = await response.json();
            
            // Remove loading indicator
            removeElement(loadingId);

             if (!response.ok) {
                 throw new Error(data.error || 'Something went wrong');
             }

            // 4. Add AI response
            addMessage(data.answer, 'ai', data.sources);

            // Update history
            chatHistory.push({ role: 'user', content: question });
            chatHistory.push({ role: 'assistant', content: data.answer });

        } catch (error) {
            removeElement(loadingId);
            addMessage(`Error: ${error.message}. Please try again later.`, 'ai');
            console.error('Chat error:', error);
        } finally {
            setLoadingState(false);
            userInput.focus();
        }
    });

    function addMessage(text, sender, sources = []) {
        const messageDiv = document.createElement('div');
        messageDiv.className = `message ${sender}-message`;
        
        // Avatar setup
        const avatarDiv = document.createElement('div');
        avatarDiv.className = `avatar ${sender}-avatar`;

        // Content setup
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        
        // Format text (simple paragraphs)
        const formattedText = formatText(text);
        contentDiv.innerHTML = formattedText;
        


        messageDiv.appendChild(avatarDiv);
        messageDiv.appendChild(contentDiv);
        chatBox.appendChild(messageDiv);
        scrollToBottom();
    }

    function addLoadingIndicator() {
        const id = 'loading-' + Date.now();
        const messageDiv = document.createElement('div');
        messageDiv.className = 'message ai-message';
        messageDiv.id = id;
        
        const contentDiv = document.createElement('div');
        contentDiv.className = 'message-content';
        contentDiv.innerHTML = `
            <div class="typing-indicator">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
        `;

        const avatarDiv = document.createElement('div');
        avatarDiv.className = 'avatar ai-avatar';

        messageDiv.appendChild(avatarDiv);
        messageDiv.appendChild(contentDiv);
        
        chatBox.appendChild(messageDiv);
        scrollToBottom();
        
        return id;
    }

    function removeElement(id) {
        const element = document.getElementById(id);
        if (element) {
            element.remove();
        }
    }

    function formatText(text) {
        if (!text) return '';
        // Basic Markdown-like formatting to HTML
        let html = text
            // Escape HTML
            .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
            // Bold
            .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
            // Italic
            .replace(/\*(.*?)\*/g, '<em>$1</em>')
            // Newlines to <p> tags
            .split('\n\n').filter(p => p.trim() !== '')
            .map(p => `<p>${p.replace(/\n/g, '<br>')}</p>`)
            .join('');
            
        return html;
    }

    function setLoadingState(isLoading) {
        userInput.disabled = isLoading;
        sendButton.disabled = isLoading;
        if (isLoading) {
            sendButton.style.opacity = '0.7';
        } else {
            sendButton.style.opacity = '1';
        }
    }

    function scrollToBottom() {
        chatBox.scrollTop = chatBox.scrollHeight;
    }
});
