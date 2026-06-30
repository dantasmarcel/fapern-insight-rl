"""
main.py

Ponto de entrada do projeto FAPERN Insight RL.
"""

from rl.trainer import Trainer


def main():

    questions = [

        # Estado 0 (Curta)
        "Quem pode participar do edital?",

        # Estado 1 (Média)
        "Quais documentos são obrigatórios para submeter uma proposta ao edital da FAPERN?",

        # Estado 2 (Longa)
        "Quais documentos obrigatórios devem ser apresentados pelo coordenador durante a submissão da proposta e quais são os critérios utilizados pela comissão para análise documental?",

        # Estado 0 (Curta)
        "Qual o prazo de inscrição?",

        # Estado 2 (Longa)
        "Como ocorre a prestação de contas dos recursos financeiros concedidos aos projetos aprovados e quais documentos devem ser apresentados ao final da execução?",

    ]

    trainer = Trainer(
        questions=questions,
        model_name="openai",
    )

    trainer.train(
        episodes=200
    )

    trainer.plot_rewards()

    trainer.plot_epsilon()


if __name__ == "__main__":

    main()