const links = document.getElementsByTagName('a');
const youtubeLinks = [];
for (let link of links) {
    const href = link.getAttribute('href');
    if (href && (href.includes('youtube.com') || href.includes('youtu.be'))) {
        youtubeLinks.push(href);
    }
}
if (youtubeLinks.length === 0) {
    console.log('No YouTube links found.');
} else {
    const csvContent = 'YouTube URL\n' + youtubeLinks.join('\n');
    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement('a');
    const url = URL.createObjectURL(blob);
    link.setAttribute('href', url);
    link.setAttribute('download', 'youtube_links.csv');
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    console.log(`Found and saved ${youtubeLinks.length} YouTube links to youtube_links.csv`);
}