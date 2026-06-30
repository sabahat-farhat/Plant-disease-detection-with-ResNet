import { useState } from 'react'
import ConfidenceBar from './components/ConfidenceBar'
import ImageDropzone from './components/ImageDropzone'

const API_BASE = '/predict'

// Status chip colours
const STATUS = {
  idle:    'bg-gray-100 text-gray-600',
  loading: 'bg-yellow-100 text-yellow-700',
  done:    'bg-green-100 text-green-700',
  error:   'bg-red-100 text-red-700',
}

export default function App() {
  const [preview, setPreview]   = useState(null)   // data-URL for <img>
  const [result,  setResult]    = useState(null)   // API response
  const [status,  setStatus]    = useState('idle') // idle | loading | done | error
  const [errMsg,  setErrMsg]    = useState('')

  const handleImage = async (file) => {
    // Show local preview immediately — no round-trip needed for this
    setPreview(URL.createObjectURL(file))
    setResult(null)
    setStatus('loading')
    setErrMsg('')

    const form = new FormData()
    form.append('file', file)

    try {
      const res = await fetch(`${API_BASE}/`, { method: 'POST', body: form })
      if (!res.ok) {
        const body = await res.json().catch(() => ({}))
        throw new Error(body.detail ?? `HTTP ${res.status}`)
      }
      const data = await res.json()
      setResult(data)
      setStatus('done')
    } catch (err) {
      setErrMsg(err.message)
      setStatus('error')
    }
  }

  const reset = () => {
    setPreview(null)
    setResult(null)
    setStatus('idle')
    setErrMsg('')
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-green-50 to-emerald-100 p-6">
      <div className="mx-auto max-w-2xl space-y-6">

        {/* Header */}
        <header className="text-center space-y-1">
          <h1 className="text-3xl font-bold text-green-800">🌿 Plant Disease Detector</h1>
          <p className="text-gray-600 text-sm">
            Upload a leaf photo — ResNet-18 will diagnose it across 38 plant disease classes
          </p>
        </header>

        {/* Status chip */}
        <div className="flex justify-center">
          <span className={`rounded-full px-3 py-1 text-xs font-medium ${STATUS[status]}`}>
            {status === 'idle'    && 'Ready — awaiting image'}
            {status === 'loading' && 'Classifying…'}
            {status === 'done'    && 'Classification complete'}
            {status === 'error'   && `Error: ${errMsg}`}
          </span>
        </div>

        {/* Upload area */}
        <div className="rounded-3xl bg-white shadow-lg p-6 space-y-5">
          <ImageDropzone onImage={handleImage} />

          {preview && (
            <div className="flex flex-col items-center gap-3">
              <img
                src={preview}
                alt="Uploaded leaf"
                className="max-h-64 rounded-xl object-contain shadow"
              />
              <button
                onClick={reset}
                className="text-xs text-gray-400 hover:text-red-500 transition-colors"
              >
                ✕ Clear and try another
              </button>
            </div>
          )}
        </div>

        {/* Results */}
        {result && (
          <div className="rounded-3xl bg-white shadow-lg p-6 space-y-5">
            <div className="space-y-1">
              <p className="text-xs font-semibold uppercase tracking-wider text-gray-400">
                Top prediction
              </p>
              <p className="text-2xl font-bold text-green-800">
                {result.label.replace(/_/g, ' ')}
              </p>
              <p className="text-sm text-gray-500">
                Confidence: <span className="font-semibold text-green-700">{result.confidence.toFixed(1)}%</span>
              </p>
            </div>

            <hr className="border-gray-100" />

            <div className="space-y-3">
              <p className="text-xs font-semibold uppercase tracking-wider text-gray-400">
                Top 5 predictions
              </p>
              {result.top5.map((item, i) => (
                <ConfidenceBar
                  key={item.label}
                  label={item.label}
                  score={item.score}
                  isTop={i === 0}
                />
              ))}
            </div>

            <p className="text-xs text-center text-gray-300">
              Model: ResNet-18 fine-tuned on PlantVillage (38 classes)
            </p>
          </div>
        )}

        {/* How it works */}
        <div className="rounded-2xl bg-white/70 p-5 text-sm text-gray-600 space-y-2">
          <p className="font-semibold text-gray-800">How it works</p>
          <ul className="list-disc list-inside space-y-1">
            <li><strong>Transfer learning</strong> — ResNet-18 pre-trained on 1.2 M ImageNet images</li>
            <li><strong>Fine-tuning</strong> — only the final layer retrained on PlantVillage</li>
            <li><strong>Softmax</strong> — raw model scores converted to probabilities summing to 100%</li>
          </ul>
        </div>

      </div>
    </div>
  )
}
