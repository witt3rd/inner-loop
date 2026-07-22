use rung::ladder;

// ---------------------------------------------------------------------------
// Carry data
// ---------------------------------------------------------------------------

/// Everything the loop threads across iterations.
#[derive(Clone, Debug, PartialEq)]
pub struct LoopState {
    pub api_call_count: u32,
    pub max_iterations: u32,
    pub budget_remaining: u32,
    pub grace_call: bool,
}

impl LoopState {
    pub fn new(max_iterations: u32, budget: u32) -> Self {
        Self {
            api_call_count: 0,
            max_iterations,
            budget_remaining: budget,
            grace_call: false,
        }
    }
}

// ---------------------------------------------------------------------------
// Rung payloads
// ---------------------------------------------------------------------------

/// The user message that starts the turn.
#[derive(Clone, Debug, PartialEq)]
pub struct TurnRequest {
    pub user_message: String,
}

// Terminal verdict payloads
#[derive(Debug)]
pub struct TurnResult {
    pub final_response: String,
    pub api_calls_made: u32,
}

#[derive(Debug)]
pub struct IterationLimitHit {
    pub api_calls_made: u32,
}

#[derive(Debug)]
pub struct BudgetHit {
    pub api_calls_made: u32,
}

#[derive(Debug)]
pub struct InterruptInfo {
    pub at_api_call: u32,
}

#[derive(Debug)]
pub struct ContentFilterInfo {
    pub reason: String,
}

// ---------------------------------------------------------------------------
// The ladder
// ---------------------------------------------------------------------------
//
// Models conversation_loop.py:638 in Hermes:
//
//   while (api_call_count < max_iterations && budget.remaining > 0)
//       || grace_call:
//
// One chain: Idle => Calling => { terminals | continue arms }
//
// Terminals:
//   EndTurn         ✅  model said end_turn, no tool calls remain
//   MaxIterations   ❌  api_call_count >= max_iterations
//   BudgetExhausted ❌  budget consumed (after grace call if any)
//   Interrupted     ⚡  user message arrived mid-loop
//   ContentFiltered ❌  provider refused the request
//
// Continue arms (loop back, driver builds next Calling inline):
//   Iterate      -> Calling   tools executed, results appended, go again
//   GraceIterate -> Calling   budget exhausted but grace call granted
//
// Error recovery:
//   Failed(Calling) => Calling   transient API error, retry with same token

ladder!(InnerLoop {
    carry { state: LoopState }

    Idle(TurnRequest)
        => Calling(TurnRequest)
        => {
            // ── Terminals ────────────────────────────────────────────────
            EndTurn(TurnResult)                  // ✅ natural completion
            | MaxIterations(IterationLimitHit)   // ❌ count cap hit
            | BudgetExhausted(BudgetHit)         // ❌ budget consumed
            | Interrupted(InterruptInfo)         // ⚡ user interrupted
            | ContentFiltered(ContentFilterInfo) // ❌ provider refused
            // ── Continue arms (loop back) ─────────────────────────────────
            | Iterate -> Calling       // 🔄 tools executed, iterate
            | GraceIterate -> Calling  // 🔄 grace call granted
        }

    recover {
        // Transient API error — hand unconsumed Calling token back for retry
        api_retry: Failed(Calling) => Calling
    }
});

fn main() {
    let state = LoopState::new(90, 100);
    let request = TurnRequest {
        user_message: "What files are in the current directory?".to_string(),
    };

    let idle = innerloop::Idle::new(request, innerloop::Carry { state });

    println!("InnerLoop ladder — Hermes conversation_loop.py:638 in rung");
    println!();
    println!("Entry: Idle");
    println!(
        "  carry.max_iterations  = {}",
        idle.carry().state.max_iterations
    );
    println!(
        "  carry.budget_remaining = {}",
        idle.carry().state.budget_remaining
    );
    println!();
    println!("Chain:     Idle => Calling => {{ terminals | continue }}");
    println!("Terminals: EndTurn | MaxIterations | BudgetExhausted");
    println!("           Interrupted | ContentFiltered");
    println!("Continue:  Iterate -> Calling | GraceIterate -> Calling");
    println!("Error:     Failed(Calling) => Calling");
}
