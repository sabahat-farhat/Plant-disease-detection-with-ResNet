export default function ConfidenceBar({ label, score, isTop }) {
  // Make the raw class name readable: "Tomato_Late_blight" → "Tomato — Late blight"
  const pretty = label
    .replace(/_([A-Z])/g, ' $1')
    .replace(/_/g, ' ')
    .replace(/([a-z])([A-Z])/g, '$1 $2')

  return (
    <div className="space-y-1">
      <div className="flex justify-between text-sm">
        <span className={`font-medium ${isTop ? 'text-green-700' : 'text-gray-700'}`}>
          {pretty}
        </span>
        <span className={`tabular-nums ${isTop ? 'text-green-700 font-semibold' : 'text-gray-500'}`}>
          {score.toFixed(1)}%
        </span>
      </div>
      <div className="h-2 w-full rounded-full bg-gray-200">
        <div
          className={`h-2 rounded-full transition-all duration-500 ${isTop ? 'bg-green-500' : 'bg-gray-400'}`}
          style={{ width: `${score}%` }}
        />
      </div>
    </div>
  )
}
