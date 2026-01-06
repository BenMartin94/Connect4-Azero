import React, { useState } from 'react'
import './Connect4Board.css'

const Connect4Board = () => {
  // Board: 6 rows x 7 columns; 0 empty, 1 player, 2 agent
  const [board, setBoard] = useState(() => Array(6).fill(null).map(() => Array(7).fill(0)))
  const [currentPlayer, setCurrentPlayer] = useState(1) // 1 = human, 2 = agent
  const [moves, setMoves] = useState([]) // [{ by: 'player'|'agent', column: number }]
  const [aiThinking, setAiThinking] = useState(false)
  const [gameOver, setGameOver] = useState(false)
  const [winner, setWinner] = useState(null)

  // Inline fallback styles (ensures UI renders even if CSS not loaded)
  const containerStyle = { display: 'flex', flexDirection: 'column', alignItems: 'center', gap: 16 }
  const boardStyle = { background: '#1a472a', padding: 12, borderRadius: 12 }
  const rowStyle = { display: 'flex', gap: 8, marginBottom: 8 }
  const cellStyle = { width: 60, height: 60, background: '#0f2419', borderRadius: '50%', display: 'flex', alignItems: 'center', justifyContent: 'center', cursor: aiThinking ? 'not-allowed' : 'pointer', border: '2px solid #1a472a' }
  const pieceStyle = (v) => {
    if (v === 1) return { width: 45, height: 45, borderRadius: '50%', background: 'radial-gradient(circle at 30% 30%, #ff6b6b, #d63031)' }
    if (v === 2) return { width: 45, height: 45, borderRadius: '50%', background: 'radial-gradient(circle at 30% 30%, #fdcb6e, #e17055)' }
    return { width: 0, height: 0, borderRadius: '50%' }
  }

  const findDropRow = (b, col) => {
    for (let row = 5; row >= 0; row--) {
      if (b[row][col] === 0) return row
    }
    return -1
  }

  const applyMove = (b, col, playerVal) => {
    const row = findDropRow(b, col)
    if (row === -1) return null
    const nb = b.map(r => [...r])
    nb[row][col] = playerVal
    return nb
  }

  const evaluateGameOver = async (annotatedMoves) => {
    try {
      const res = await fetch('/api/is_game_over', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ moves: annotatedMoves })
      })
      const data = await res.json()
      if (data?.gameOver) {
        setGameOver(true)
        setWinner(data.winner || null)
        return true
      }
    } catch (e) {
      console.error('is_game_over request failed', e)
    }
    return false
  }

  const requestAIMove = async (annotatedMoves, currentBoard) => {
    setAiThinking(true)
    let ended = false
    try {
      const res = await fetch('/api/get_action', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ moves: annotatedMoves })
      })
      const data = await res.json()
      let aiCol = typeof data?.action === 'number' ? data.action : 0

      let nb = applyMove(currentBoard, aiCol, 2)
      if (!nb) {
        for (let c = 0; c < 7 && !nb; c++) nb = applyMove(currentBoard, c, 2)
      }
      if (nb) {
        setBoard(nb)
        const newMoves = [...annotatedMoves, { by: 'agent', column: aiCol }]
        setMoves(newMoves)
        ended = await evaluateGameOver(newMoves)
      }
    } catch (e) {
      console.error('AI move request failed', e)
    } finally {
      if (!ended) setCurrentPlayer(1)
      setAiThinking(false)
    }
  }

  const handleColumnClick = async (col) => {
    if (gameOver || aiThinking || currentPlayer !== 1) return

    const nb = applyMove(board, col, 1)
    if (!nb) return

    setBoard(nb)
    const newMoves = [...moves, { by: 'player', column: col }]
    setMoves(newMoves)

    const ended = await evaluateGameOver(newMoves)
    if (ended) return

    setCurrentPlayer(2)
    await requestAIMove(newMoves, nb)
  }

  const resetGame = () => {
    setBoard(Array(6).fill(null).map(() => Array(7).fill(0)))
    setMoves([])
    setCurrentPlayer(1)
    setAiThinking(false)
    setGameOver(false)
    setWinner(null)
  }

  const getCellClass = (value) => {
    if (value === 0) return 'cell empty'
    if (value === 1) return 'cell player'
    if (value === 2) return 'cell ai'
    return 'cell'
  }

  return (
    <div className="connect4-container" style={containerStyle}>
      <div className="game-info">
        <div className="current-player">
          {aiThinking
            ? 'AI is thinking…'
            : gameOver
              ? (winner ? `${winner === 'player' ? 'You' : 'AI'} Won!` : "It's a Tie!")
              : `Current Player: ${currentPlayer === 1 ? 'You' : 'AI'}`}
        </div>
        {gameOver && (
          <div className="game-result">
            {winner ? `${winner === 'player' ? 'You' : 'AI'} Won!` : "It's a Tie!"}
          </div>
        )}
      </div>

      <div className="board" style={boardStyle}>
        {board.map((row, rowIndex) => (
          <div key={rowIndex} className="row" style={rowStyle}>
            {row.map((cell, colIndex) => (
              <div
                key={`${rowIndex}-${colIndex}`}
                className={getCellClass(cell)}
                style={cellStyle}
                onClick={() => handleColumnClick(colIndex)}
                aria-label={`Column ${colIndex + 1}`}
                role="button"
              >
                <div className="piece" style={pieceStyle(cell)} />
              </div>
            ))}
          </div>
        ))}
      </div>

      <div className="game-controls">
        <button onClick={resetGame} className="reset-button" disabled={aiThinking}>
          New Game
        </button>
      </div>
    </div>
  )
}

export default Connect4Board

