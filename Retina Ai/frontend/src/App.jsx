import { useState } from 'react'
import axios from 'axios'
import './App.css'

const API_BASE_URL = (() => {
  const configuredBaseUrl = import.meta.env.VITE_API_BASE_URL?.trim()
  if (configuredBaseUrl) {
    return configuredBaseUrl.replace(/\/$/, '')
  }

  const currentUrl = new URL(window.location.href)
  if (currentUrl.port === '5173' || currentUrl.port === '5174' || currentUrl.port === '5175') {
    return `${currentUrl.protocol}//${currentUrl.hostname}:8000`
  }

  return currentUrl.origin
})()

export default function App() {
  const formatProvider = (p) => {
    if (!p) return 'LLM'
    const key = p.toLowerCase()
    if (key === 'groq') return 'Groq'
    if (key === 'gemini') return 'Gemini'
    if (key === 'ollama') return 'Ollama'
    return p.charAt(0).toUpperCase() + p.slice(1)
  }

  const PROVIDER = formatProvider(import.meta.env.VITE_LLM_PROVIDER || '')

  const [uploadedImage, setUploadedImage] = useState(null)
  const [prediction, setPrediction] = useState(null)
  const [confidence, setConfidence] = useState(null)
  const [heatmap, setHeatmap] = useState(null)
  const [overlay, setOverlay] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [chatInput, setChatInput] = useState('What are the early signs of diabetic retinopathy?')
  const [chatMessages, setChatMessages] = useState([
    {
      id: 'welcome',
      role: 'assistant',
      content:
        'Hi, I’m Retina AI. Ask me about diabetic retinopathy, retinal findings, symptoms, or treatment options.',
      sources: []
    }
  ])
  const [chatLoading, setChatLoading] = useState(false)
  const [report, setReport] = useState(null)
  const [reportLoading, setReportLoading] = useState(false)
  const [reportLlM, setReportLlM] = useState(null)
  const [reportFallback, setReportFallback] = useState(null)
  const [ragSources, setRagSources] = useState([])

  const normalizedReport = report?.trim()
  const normalizedFallbackReport = reportFallback?.trim()
  const normalizedLlmReport = reportLlM?.trim()
  const showLlmReport =
    Boolean(normalizedLlmReport) &&
    normalizedLlmReport !== normalizedFallbackReport &&
    normalizedLlmReport !== normalizedReport

  const handleUpload = async (e) => {
    const file = e.target.files[0]
    if (!file) return

    setError(null)
    setUploadedImage(URL.createObjectURL(file))

    const formData = new FormData()
    formData.append('file', file)

    try {
      setLoading(true)
      const response = await axios.post(`${API_BASE_URL}/predict`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })

      setPrediction(response.data.label)
      setConfidence(response.data.confidence)
      setHeatmap(`data:image/png;base64,${response.data.heatmap}`)
      setOverlay(`data:image/png;base64,${response.data.overlay}`)
    } catch (err) {
      setError(`Backend connection failed: ${err.message}`)
      console.error(err)
    } finally {
      setLoading(false)
    }
  }

  const askRag = async () => {
    const query = chatInput.trim()
    if (!query) return

    const userMessage = { id: `user-${Date.now()}`, role: 'user', content: query }
    const pendingId = `assistant-${Date.now()}`

    setChatMessages((current) => [
      ...current,
      userMessage,
      { id: pendingId, role: 'assistant', content: 'Thinking…', sources: [], pending: true }
    ])
    setChatInput('')
    setChatLoading(true)
    setError(null)

    try {
      const response = await axios.post(`${API_BASE_URL}/rag/query`, {
        query,
        top_k: 3
      })

      const answer = response.data.answer || 'No answer returned.'
      const sources = Array.isArray(response.data.retrieved) ? response.data.retrieved : []
      setChatMessages((current) =>
        current.map((message) =>
          message.id === pendingId
            ? { ...message, content: answer, sources, pending: false }
            : message
        )
      )
    } catch (err) {
      const fallback = 'I could not reach the knowledge base right now. Please try again.'
      setChatMessages((current) =>
        current.map((message) =>
          message.id === pendingId
            ? { ...message, content: fallback, sources: [], pending: false }
            : message
        )
      )
      setError(`RAG query failed: ${err.message}`)
    } finally {
      setChatLoading(false)
    }
  }

  const generateReport = async () => {
    if (!prediction || confidence == null) return

    setReportLoading(true)
    setReport(null)

    try {
      const response = await axios.post(`${API_BASE_URL}/rag/generate_report`, {
        prediction,
        confidence
      })

      const llm = response.data.llm_report || null
      setReport(llm || 'No report returned')
      setReportLlM(llm)
      setReportFallback(null)
      setRagSources(Array.isArray(response.data.retrieved) ? response.data.retrieved : [])
    } catch (err) {
      setReport(`Error: ${err.message}`)
    } finally {
      setReportLoading(false)
    }
  }

  return (
    <div className="container">
      <div className="header">
        <h1>🔬 Retina AI</h1>
        <p>Advanced Diabetic Retinopathy Detection & Analysis</p>
      </div>

      <div className="card upload-card">
        <h2>📸 Upload Retina Scan</h2>
        <p className="subtitle">High-resolution PNG, JPG or JPEG images</p>
        <input
          type="file"
          accept="image/*"
          onChange={handleUpload}
          className="file-input"
          id="file-upload"
        />
      </div>

      <div className="card rag-panel">
        <div className="chat-header">
          <div>
            <h2>🧠 Retina AI Chat</h2>
            <p className="subtitle">Ask follow-up questions like a normal chatbot.</p>
          </div>
          <span className="chat-status">{chatLoading ? 'Typing…' : 'Online'}</span>
        </div>

        <div className="chat-window">
          {chatMessages.map((message) => (
            <div key={message.id} className={`chat-row ${message.role}`}>
              <div className={`chat-bubble ${message.role}`}>
                <div className="chat-role">{message.role === 'user' ? 'You' : 'Retina AI'}</div>
                <div className="chat-content">{message.content}</div>
                {message.role === 'assistant' && message.sources?.length > 0 && (
                  <div className="source-list chat-sources">
                    {message.sources.map((source, index) => (
                      <span key={`${message.id}-${source.source || index}`} className="source-pill">
                        {source.source || source.metadata?.source || `source-${index + 1}`}
                      </span>
                    ))}
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>

        <div className="chat-composer">
          <input
            className="chat-input"
            value={chatInput}
            onChange={(e) => setChatInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault()
                if (!chatLoading) askRag()
              }
            }}
            placeholder="Ask a question about retinal disease..."
          />
          <button className="rag-button" onClick={askRag} disabled={chatLoading}>
            {chatLoading ? 'Sending…' : 'Send'}
          </button>
        </div>
      </div>

      {error && (
        <div className="card error-card">
          <p className="error-text">⚠️ {error}</p>
        </div>
      )}

      {loading && (
        <div className="card loading-card">
          <p className="loading-text">⏳ Running AI Analysis</p>
        </div>
      )}

      {prediction && (
        <>
          <div className="card results-card">
            <div className="result-section">
              <h3>🏥 Diagnosis Result</h3>
              <p className={`prediction-label ${prediction.includes('Diabetic') ? 'diabetic' : 'normal'}`}>
                {prediction}
              </p>
            </div>
            <div className="result-section">
              <h3>📊 Confidence Score</h3>
              <p className="confidence-score">{confidence}%</p>
              <div className="progress-bar">
                <div className="progress-fill" style={{ width: `${confidence}%` }}></div>
              </div>
              <div className="action-row">
                <button className="rag-button secondary" onClick={generateReport} disabled={reportLoading}>
                  {reportLoading ? 'Generating report...' : 'Generate Clinical Report'}
                </button>
              </div>
            </div>
          </div>

          <div className="images-grid">
            <div className="image-card">
              <h4>🖼️ Original Retina</h4>
              {uploadedImage && <img src={uploadedImage} alt="Original Retina" />}
            </div>
            <div className="image-card">
              <h4>🔥 Grad-CAM Heatmap</h4>
              {heatmap && <img src={heatmap} alt="Grad-CAM Heatmap" />}
            </div>
            <div className="image-card">
              <h4>🎨 Overlay Visualization</h4>
              {overlay && <img src={overlay} alt="Overlay Visualization" />}
            </div>
          </div>

          <div className="details-grid">
            <div className="card detail-card">
              <h3>📋 Prediction Details</h3>
              <div className="detail-row">
                <span>Diagnosis:</span>
                <span>{prediction}</span>
              </div>
              <div className="detail-row">
                <span>Confidence:</span>
                <span>{confidence}%</span>
              </div>
              <div className="detail-row">
                <span>Status:</span>
                <span className={prediction.includes('Diabetic') ? 'diabetic' : 'normal'}>
                  {prediction.includes('Diabetic') ? '⚠️ Requires Attention' : '✅ Normal'}
                </span>
              </div>
            </div>

            <div className="card detail-card">
              <h3>🔍 AI Explanation</h3>
              <p>
                The model analyzed retinal vessel structures, lesions, exudates and hemorrhage patterns using
                EfficientNet architecture. Grad-CAM highlights the medically important retinal regions that influenced
                the final diagnosis prediction.
              </p>
            </div>

            <div className="card detail-card">
              <h3>✅ Key Findings</h3>
              <ul className="findings-list">
                <li>Retinal vessel analysis</li>
                <li>Lesion localization</li>
                <li>Grad-CAM explainability</li>
                <li>AI-assisted diagnosis</li>
              </ul>
            </div>
          </div>

          <div className="card detail-card">
            <h3>📝 Clinical Notes</h3>
            <p style={{ marginBottom: '15px', color: '#5a7a8a', lineHeight: '1.6' }}>
              This AI system is designed as a screening tool to assist healthcare professionals. It should not be used
              as a sole diagnostic tool. Always consult with an ophthalmologist or retinologist for formal diagnosis
              and treatment recommendations.
            </p>
            <p style={{ color: '#5a7a8a', fontSize: '0.9em', lineHeight: '1.6' }}>
              <strong>Disclaimer:</strong> Results should be validated by qualified medical professionals. This system
              provides probabilistic predictions based on model training and should be used in conjunction with clinical
              judgment.
            </p>
          </div>

          {(reportFallback || reportLlM || report) && (
            <div className="card detail-card">
              <h3>🧾 AI Clinical Report</h3>
              <div style={{ marginBottom: 12 }}>
                <strong>{PROVIDER}-generated clinical report:</strong>
                <pre className="rag-answer-text">{reportLlM || report}</pre>
              </div>

              {ragSources.length > 0 && (
                <div className="source-list" style={{ marginTop: '16px' }}>
                  {ragSources.map((source, index) => (
                    <span key={`${source.source || index}-report-${index}`} className="source-pill">
                      {source.source || source.metadata?.source || `source-${index + 1}`}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}
        </>
      )}
    </div>
  )
}
