const TG_TOKEN = "നിങ്ങളുടെ_TELEGRAM_BOT_TOKEN";
const ALLOWED_CHAT_ID = "നിങ്ങളുടെ_TELEGRAM_CHAT_ID";
const GH_USER = "നിങ്ങളുടെ_GITHUB_USERNAME";
const GH_REPO = "malayalam-cartoon-bot";
const GH_TOKEN = "നിങ്ങളുടെ_GITHUB_PERSONAL_ACCESS_TOKEN";

function doPost(e) {
  const update = JSON.parse(e.postData.contents);
  if (!update.message || !update.message.text) return;

  const chatId = String(update.message.chat.id);
  const text = update.message.text.trim();

  if (chatId !== ALLOWED_CHAT_ID) return;
  if (text === "/start" || text === "/help") {
    replyTg(chatId,
      "👋 സ്വാഗതം! ഏത് മോഡ് വേണമെന്ന് തുടക്കത്തിൽ എഴുതുക:\n\n" +
      "📖 #narration <കഥ>  — കഥ പറയുന്ന ആനിമേഷൻ\n" +
      "💬 #dialogue <സംഭാഷണം>  — കഥാപാത്രങ്ങൾ സംസാരിക്കുന്നത്\n" +
      "🔬 #explain <വിഷയം>  — വിശദീകരണം, ഉദാ: #explain പെട്രോൾ പമ്പ് എങ്ങനെ പ്രവർത്തിക്കുന്നു\n\n" +
      "മോഡ് എഴുതിയില്ലെങ്കിൽ ഞാൻ തന്നെ തിരഞ്ഞെടുക്കും.");
    return;
  }

  const url = `https://api.github.com/repos/${GH_USER}/${GH_REPO}/dispatches`;
  const payload = {
    event_type: "generate_cartoon",
    client_payload: { story_script: text }
  };

  const res = UrlFetchApp.fetch(url, {
    method: "post",
    contentType: "application/json",
    headers: {
      Authorization: "Bearer " + GH_TOKEN,
      Accept: "application/vnd.github+json"
    },
    payload: JSON.stringify(payload),
    muteHttpExceptions: true
  });

  if (res.getResponseCode() === 204) {
    replyTg(chatId, "🚀 സ്ക്രിപ്റ്റ് GitHub-ലേക്ക് അയച്ചു! 3-4 മിനിറ്റിനുള്ളിൽ 2D കാർട്ടൂൺ വീഡിയോ തയ്യാറായി YouTube ലിങ്ക് ഇവിടെ ലഭിക്കും.");
  } else {
    replyTg(chatId, "❌ GitHub ട്രിഗർ ചെയ്യാൻ കഴിഞ്ഞില്ല: " + res.getContentText());
  }
}

function replyTg(chatId, msg) {
  UrlFetchApp.fetch(`https://api.telegram.org/bot${TG_TOKEN}/sendMessage`, {
    method: "post",
    contentType: "application/json",
    payload: JSON.stringify({ chat_id: chatId, text: msg })
  });
}

// ഈ ഫംഗ്ഷൻ ഒരിക്കൽ മാത്രം Run ചെയ്യുക (Webhook സെറ്റ് ചെയ്യാൻ)
function setWebhook() {
  const webAppUrl = "ഇവിടെ_DEPLOY_ചെയ്ത_WEB_APP_URL_നൽകുക";
  const res = UrlFetchApp.fetch(`https://api.telegram.org/bot${TG_TOKEN}/setWebhook?url=${encodeURIComponent(webAppUrl)}`);
  Logger.log(res.getContentText());
}
