// Lightweight VS Code entrypoint for Zest (.zest) using the built-in `zest lsp`.
const cp = require("child_process");
const vscode = require("vscode");
const { LanguageClient, TransportKind } = require("vscode-languageclient/node");

let client = null;
let outputChannel = null;

function getZestPath() {
  return vscode.workspace.getConfiguration("zest").get("path", "zest") || "zest";
}

async function startClient() {
  const config = vscode.workspace.getConfiguration("zest");
  if (!config.get("lsp.enable", true)) {
    return;
  }

  const command = getZestPath();
  const serverOptions = {
    command,
    args: ["lsp"],
    transport: TransportKind.stdio,
  };

  const clientOptions = {
    documentSelector: [{ scheme: "file", language: "zest" }],
    outputChannel,
  };

  client = new LanguageClient("zest-lsp", "Zest Language Server", serverOptions, clientOptions);
  await client.start();
}

async function restartClient() {
  if (client) {
    const active = client;
    client = null;
    await active.stop();
  }
  await startClient();
  vscode.window.showInformationMessage("Zest Language Server restarted.");
}

async function explainDiagnosticCode() {
  const code = await vscode.window.showInputBox({
    prompt: "Enter a Zest diagnostic code (e.g. zest.core.leak or leak) or leave blank for --list",
    placeHolder: "zest.core.leak",
  });
  if (code === undefined) return;

  const trimmed = code.trim();
  const args = trimmed.length > 0 ? ["explain", trimmed] : ["explain", "--list"];
  const command = getZestPath();

  cp.execFile(command, args, { maxBuffer: 1024 * 1024 }, (err, stdout, stderr) => {
    outputChannel.clear();
    if (stdout) outputChannel.append(stdout);
    if (stderr) outputChannel.append(stderr);
    if (err && !stdout && !stderr) {
      outputChannel.appendLine(`Failed to run '${command} ${args.join(" ")}': ${err.message}`);
    }
    outputChannel.show(true);
  });
}

async function activate(context) {
  outputChannel = vscode.window.createOutputChannel("Zest");
  context.subscriptions.push(outputChannel);

  context.subscriptions.push(
    vscode.commands.registerCommand("zest.restartLsp", restartClient),
    vscode.commands.registerCommand("zest.explainCode", explainDiagnosticCode),
    {
      dispose: () => {
        if (client) {
          const active = client;
          client = null;
          active.stop();
        }
      },
    }
  );

  context.subscriptions.push(
    vscode.workspace.onWillSaveTextDocument((event) => {
      if (event.document.languageId !== "zest") return;
      const formatOnSave = vscode.workspace.getConfiguration("zest").get("formatOnSave", false);
      if (!formatOnSave) return;

      event.waitUntil(
        vscode.commands.executeCommand(
          "vscode.executeFormatDocumentProvider",
          event.document.uri,
          { tabSize: 4, insertSpaces: true }
        )
      );
    })
  );

  try {
    await startClient();
  } catch (err) {
    outputChannel.appendLine(`Failed to start Zest Language Server: ${err.message}`);
    vscode.window.showWarningMessage(
      `Could not start 'zest lsp'. Verify 'zest.path' points to your zest binary.`
    );
  }
}

async function deactivate() {
  if (client) {
    const active = client;
    client = null;
    await active.stop();
  }
}

module.exports = { activate, deactivate };
