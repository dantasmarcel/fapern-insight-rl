"""
environment.py

Ambiente de Aprendizado por Reforço.

Cada episódio corresponde à execução do pipeline RAG
utilizando uma configuração escolhida pelo agente.
"""

from rag.rag import answer

from rl.actions import get_action
from rl.reward import calculate_reward
from rl.states import (
    State,
    classify_question_length,
)


class RAGEnvironment:

    def __init__(self, model_name="openai"):

        self.model_name = model_name

        self.question = None

        self.done = False

    def reset(self, question: str):

        self.question = question

        self.done = False

        state = State(

            question_length=classify_question_length(question)

        )

        return state

    def step(self, action_id: int):

        action = get_action(action_id)

        response, sources, metrics = answer(

            question=self.question,

            model_name=self.model_name,

            top_k=action.top_k,

            use_reranker=action.use_reranker,

        )

        reward = calculate_reward(

            execution_time=metrics["timings"]["total"],

            retrieved_docs=metrics["retrieved_docs"],

            use_reranker=action.use_reranker,

        )

        next_state = State(

            question_length=classify_question_length(
                self.question
            )

        )

        self.done = True

        info = {

            "response": response,

            "sources": sources,

            "metrics": metrics,

            "action": action,

        }

        return (

            next_state,

            reward,

            self.done,

            info,

        )