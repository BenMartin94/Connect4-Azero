import React, { useState } from 'react'
import './App.css'
import Connect4Board from './components/Connect4Board'

function App() {
  return (
    <div className="App">
      <header className="app-header">
        <h1>Connect 4 - AlphaZero Bot</h1>
        <p>Play against a trained AlphaZero AI</p>
      </header>

      <main className="app-main">
        <Connect4Board />
      </main>

      <footer className="app-footer">
        <p>Powered by AlphaZero Neural Network & MCTS</p>
      </footer>
    </div>
  )
}

export default App
