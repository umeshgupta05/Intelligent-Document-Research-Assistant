import { useEffect, useRef, useState } from 'react'
import './App.css'

const ACCEPTED_FILES = '.pdf,.docx,.txt,.md,.jpg,.jpeg,.png'

async function api(path, options) {
  const response = await fetch(path, options)
  if (!response.ok) {
    const body = await response.json().catch(() => ({}))
    throw new Error(body.detail || 'The request could not be completed.')
  }
  return response.json()
}

function Reference({ reference }) {
  if (typeof reference !== 'string') {
    return (
      <figure className="image-reference" key={reference.url}>
        <img src={reference.url} alt={reference.source} />
        <figcaption>{reference.source}</figcaption>
      </figure>
    )
  }

  const link = reference.match(/^\[(.+)\]\((https?:\/\/.+)\)$/)
  if (link) {
    return (
      <a key={reference} href={link[2]} target="_blank" rel="noreferrer">
        {link[1]}
      </a>
    )
  }
  return <p key={reference}>{reference}</p>
}

function App() {
  const [files, setFiles] = useState([])
  const [messages, setMessages] = useState([])
  const [selectedFiles, setSelectedFiles] = useState([])
  const [question, setQuestion] = useState('')
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [busy, setBusy] = useState(false)
  const [loading, setLoading] = useState(true)
  const fileInput = useRef(null)
  const messageList = useRef(null)

  useEffect(() => {
    api('/api/state')
      .then((state) => {
        setFiles(state.files)
        setMessages(state.messages)
      })
      .catch((requestError) => setError(requestError.message))
      .finally(() => setLoading(false))
  }, [])

  useEffect(() => {
    messageList.current?.scrollTo({
      top: messageList.current.scrollHeight,
      behavior: 'smooth',
    })
  }, [messages, busy])

  async function indexFiles(event) {
    event.preventDefault()
    if (!selectedFiles.length) return

    setBusy(true)
    setError('')
    setNotice('')
    const formData = new FormData()
    selectedFiles.forEach((file) => formData.append('files', file))
    try {
      const result = await api('/api/documents', { method: 'POST', body: formData })
      setFiles(result.files)
      setNotice(`Indexed ${result.added.chunks} text chunks and ${result.added.images} images.`)
      setSelectedFiles([])
      if (fileInput.current) fileInput.current.value = ''
    } catch (requestError) {
      setError(requestError.message)
    } finally {
      setBusy(false)
    }
  }

  async function clearDocuments() {
    setError('')
    try {
      await api('/api/documents/clear', { method: 'POST' })
      setFiles([])
      setNotice('Indexed documents cleared.')
    } catch (requestError) {
      setError(requestError.message)
    }
  }

  async function clearConversation() {
    setError('')
    try {
      await api('/api/chat/clear', { method: 'POST' })
      setMessages([])
      setNotice('Conversation cleared.')
    } catch (requestError) {
      setError(requestError.message)
    }
  }

  async function sendQuestion(event) {
    event.preventDefault()
    const prompt = question.trim()
    if (!prompt || busy) return

    setBusy(true)
    setQuestion('')
    setError('')
    try {
      const result = await api('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ question: prompt }),
      })
      setMessages((current) => [
        ...current,
        { role: 'user', content: prompt },
        {
          role: 'assistant',
          content: result.answer,
          source: result.source,
          references: result.references,
          steps: result.steps,
        },
      ])
    } catch (requestError) {
      setQuestion(prompt)
      setError(requestError.message)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="/" aria-label="Document Research home">
          <span className="brand-mark">D</span>
          <span>
            <strong>DocuMind</strong>
            <small>Research assistant</small>
          </span>
        </a>

        <section className="sidebar-section">
          <div className="section-heading">
            <h2>Knowledge base</h2>
            <span className="file-count">{files.length}</span>
          </div>
          <p className="section-description">
            Add documents and images to search in your conversation.
          </p>
          <form className="upload-form" onSubmit={indexFiles}>
            <label className="file-picker">
              <span className="upload-icon">↑</span>
              <span>{selectedFiles.length ? `${selectedFiles.length} selected` : 'Choose files'}</span>
              <input
                ref={fileInput}
                type="file"
                accept={ACCEPTED_FILES}
                multiple
                onChange={(event) => setSelectedFiles(Array.from(event.target.files || []))}
              />
            </label>
            <button className="button button-primary full-width" type="submit" disabled={!selectedFiles.length || busy}>
              {busy ? 'Working…' : 'Add to knowledge base'}
            </button>
          </form>

          <ul className="file-list">
            {files.map((file) => (
              <li key={file}>
                <span className="file-icon">{/\.(png|jpe?g)$/i.test(file) ? '▧' : '▤'}</span>
                <span title={file}>{file}</span>
              </li>
            ))}
            {!files.length && <li className="empty-files">No files indexed yet.</li>}
          </ul>
          <button className="button button-quiet full-width" type="button" onClick={clearDocuments} disabled={!files.length || busy}>
            Clear knowledge base
          </button>
        </section>

        <div className="sidebar-footer">
          <span className="status-dot" />
          <span>Private workspace</span>
          <button className="text-button" type="button" onClick={clearConversation} disabled={!messages.length || busy}>
            Clear chat
          </button>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div>
            <p className="eyebrow">YOUR WORKSPACE</p>
            <h1>Document research</h1>
          </div>
          <span className="topbar-badge">{files.length ? `${files.length} files indexed` : 'Ready when you are'}</span>
        </header>

        <section className="conversation" ref={messageList} aria-live="polite">
          {loading ? (
            <div className="loading-state">Loading your workspace…</div>
          ) : messages.length ? (
            messages.map((message, index) => (
              <article className={`message message-${message.role}`} key={`${index}-${message.role}`}>
                {message.role === 'assistant' && <span className="assistant-mark">D</span>}
                <div className="message-body">
                  <div className="message-meta">
                    <strong>{message.role === 'assistant' ? 'DocuMind' : 'You'}</strong>
                    {message.source && <span>{message.source}</span>}
                  </div>
                  <p className="message-content">{message.content}</p>
                  {message.references?.length > 0 && (
                    <div className="references">
                      <span className="reference-label">References</span>
                      <div className="reference-list">
                        {message.references.map((reference, referenceIndex) => (
                          <Reference reference={reference} key={reference.url || `${referenceIndex}-${reference}`} />
                        ))}
                      </div>
                    </div>
                  )}
                  {message.steps?.length > 0 && (
                    <details className="steps">
                      <summary>How this answer was found</summary>
                      <span>{message.steps.join(' · ')}</span>
                    </details>
                  )}
                </div>
              </article>
            ))
          ) : (
            <div className="welcome">
              <span className="welcome-icon">✳</span>
              <p className="eyebrow">YOUR RESEARCH STARTS HERE</p>
              <h2>What would you like to discover?</h2>
              <p>Ask a question about your documents or images, or start with a general question.</p>
              <div className="suggestion-list">
                <button type="button" onClick={() => setQuestion('Summarize the key points in my documents.')}>
                  Summarize my documents
                </button>
                <button type="button" onClick={() => setQuestion('What is shown in the images I uploaded?')}>
                  Explore my images
                </button>
              </div>
            </div>
          )}
          {busy && <div className="thinking"><span /> DocuMind is thinking…</div>}
        </section>

        {(error || notice) && (
          <div className={`feedback ${error ? 'feedback-error' : ''}`} role="status">
            {error || notice}
            <button type="button" onClick={() => { setError(''); setNotice('') }} aria-label="Dismiss message">×</button>
          </div>
        )}

        <form className="composer" onSubmit={sendQuestion}>
          <label className="sr-only" htmlFor="question">Ask a question</label>
          <textarea
            id="question"
            value={question}
            onChange={(event) => setQuestion(event.target.value)}
            onKeyDown={(event) => {
              if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault()
                event.currentTarget.form.requestSubmit()
              }
            }}
            placeholder="Ask a question about your files…"
            rows={1}
            disabled={busy}
          />
          <button className="send-button" type="submit" disabled={!question.trim() || busy} aria-label="Send question">
            ↑
          </button>
          <p>Answers are grounded in your indexed files when relevant.</p>
        </form>
      </main>
    </div>
  )
}

export default App
